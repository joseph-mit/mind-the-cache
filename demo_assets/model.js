"use strict";

const methods = {
  baseline: ["Baseline", "Allocate a fresh cache for each request. Supply an index for every row the GPU writes."],
  ranged_writes: ["Range writes", "Write the same rows by giving the GPU one start and end address per range."],
  hh_layout: ["Head → head", "The writer and reader both use head-major order. Each head’s tokens sit together, so the reader can use the same buffer without a copy."],
  hn_layout: ["Head → token", "The writer groups tokens by head (head-major). The reader groups heads by token (token-major). Copying each new group puts it in the reader’s order."],
  ml_patch: ["Search winner", "Program search found this sampler (ML patch). It writes adjacent groups together and keeps their sizes on the CPU so each step can start without waiting for a size from the GPU."],
  final_query_only: ["Last layer", "Only the new queries predict tokens. Skip the other output rows in the last layer."],
  split_unified_fixed: ["Split attention", "One GPU kernel handles earlier patches and position markers separately, skipping forbidden pairs. It processes fixed-size blocks of rows called tiles."],
  direct_reader: ["Direct reader", "Read temporary rows where the model computed them. This avoids copying them into the cache."],
  fused_reader: ["Fused reader", "Compute temporary keys and values inside the GPU program that uses them. This saves a trip to memory."]
};
const overviewIDs = ["baseline","ranged_writes","ml_patch"];
const ids = Object.keys(methods);
const sum = xs => xs.reduce((a,b) => a+b,0);
const clamp = (x,lo,hi) => Math.min(hi,Math.max(lo,x));
const range = n => Array.from({length:n},(_,i) => i);
const prefix = xs => xs.reduce((seq,n) => {seq.push(seq.at(-1)+n); return seq},[0]);

function schedule(groups, order) {
  if (!Array.isArray(groups) || !groups.length || groups.some(n=>!Number.isInteger(n)||n<1)
    || sum(groups)!==256 || !Array.isArray(order) || order.length!==256
    || new Set(order).size!==256 || order.some(n=>!Number.isInteger(n)||n<0||n>255)) {
    throw Error("The schedule must cover all 256 positions once.");
  }
  const offsets = prefix(groups);
  const rank = [], when = [];
  order.forEach((p,i) => {
    rank[p] = i+1;
    when[p] = offsets.findIndex(n=>n>i);
  });
  function bounds(step) {
    // Include slot zero for the class. The last group never has a following commit.
    const start = step===1 ? 0 : offsets[step-2]+1;
    const mark = offsets[step-1]+1, end = offsets[step]+1;
    return {start,mark,end,prior:mark-1,size:end-mark,added:mark-start};
  }
  return {groups,order,rank,offsets,when,bounds,n:groups.length};
}
const plan = schedule(STUDY.group_sizes, STUDY.spatial_order);
const regrouped = STUDY.regroup.arms.map(x=>schedule(x.groups,plan.order));
const profile = n => STUDY.execs.map(x => ({...x,total:x.setup+n*x.ms}));
const earliest = counts => counts.findIndex(n=>n>0)+1;
const stepsDone = (marks,elapsed) => marks.filter(ms=>ms<=elapsed).length;

function compareIDs(a,b,layout) {
  if (!a || !b || a.length!==256 || b.length!==256) return null;
  const changed = layout.order.filter(p=>a[p]!==b[p]);
  const counts = Array(layout.n).fill(0);
  changed.forEach(p=>counts[layout.when[p]-1]++);
  return {changed,counts:prefix(counts).slice(1)};
}

function validateRun(data) {
  const layout = schedule(data.groups,data.order);
  if (!["legacy","after_sample"].includes(data.boundary) || data.format!=="cache-race-v2" || !Array.isArray(data.rows) || data.rows.length<2 ||
    data.rows.length>9 || new Set(data.rows.map(r=>r.id)).size!==data.rows.length ||
    !Number.isInteger(data.batch) || data.batch<1 || data.batch>64 ||
    !Number.isInteger(data.cid) || data.cid<0 || data.cid>999 || !Number.isInteger(data.seed) ||
    typeof data.gpu!=="string" || !Number.isFinite(data.cfg)) throw Error("Invalid recording settings.");
  for (const row of data.rows) {
    if (typeof row.id!=="string" || !Object.hasOwn(methods,row.id) || !Array.isArray(row.marks) || row.marks.length!==layout.n ||
      !Number.isFinite(row.total) || row.total<=0 ||
      row.marks.some((n,i)=>!Number.isFinite(n)||n<0||n>row.total||(i>0&&n<row.marks[i-1]))) {
      throw Error("Each run needs one complete sequence of step times followed by decoding.");
    }
    if (!Array.isArray(row.tokens) || row.tokens.length!==data.batch ||
      row.tokens.some(v=>!Array.isArray(v)||v.length!==256||v.some(n=>!Number.isInteger(n)||n<0||n>16383))) {
      throw Error("The token data are incomplete.");
    }
    if (!Array.isArray(row.images) || row.images.length!==data.batch ||
      row.images.some(src=>typeof src!=="string"||!/^data:image\/(jpeg|png);base64,[a-zA-Z0-9+/]+=*$/.test(src))) {
      throw Error("A recorded image is missing or unreadable.");
    }
    if (row.hashes && (!Array.isArray(row.hashes) || row.hashes.length!==data.batch ||
      row.hashes.some(h=>typeof h!=="string"||!/^[0-9a-f]{64}$/.test(h)))) throw Error("Invalid RGB digest.");
  }
  if (!data.rows.some(r=>r.id==="baseline")) throw Error("This recording needs a baseline.");
  data.rows.sort((a,b)=>ids.indexOf(a.id)-ids.indexOf(b.id));
  return layout;
}

// The recorded PNGs share storage when several implementations return the same bytes.
const recordings = new Map();
function addRecording(data,images) {
  for (const row of data.rows) {
    row.images=["data:image/png;base64,"+images[row.image]];
    delete row.image;
  }
  validateRun(data);
  recordings.set(data.cid,data);
}

// Older clocks marked the logits before sampling. The next event confirms
// completion of the preceding group. The search implementation recorded after sampling.
function progressAt(row,layout,time,boundary) {
  if(time>=row.total-1e-6) return [layout.n,layout.n];
  const seen=stepsDone(row.marks,time);
  const early=boundary==="legacy" && row.id!=="ml_patch";
  return [early?Math.max(0,seen-1):seen,seen];
}

// Only the RandAR A100 table gives milliseconds for a whole batch.
// The other three series already give milliseconds per decoded image.
function perImage(model,gpu,batch) {
  const hit=STUDY.transfer.find(v=>v[0]===model&&v[1].startsWith(gpu)&&v[2]===batch);
  const divisor=model==="RandAR"&&gpu==="A100"?batch:1;
  const a=hit[3]/divisor, f=hit[4]/divisor;
  return {device:hit[1],a,f,save:1-f/a};
}
