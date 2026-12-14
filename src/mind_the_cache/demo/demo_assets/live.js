"use strict";

let sourceMode="recorded", backend=null, record=recordings.get(292), sampleIndex=0, controller=null;
const defaultSeed=cid=>recordings.get(cid)?.seed??({483:12,980:16,817:32,973:25,985:13}[cid]??0);
const endpoint=(name,params={})=>"api/"+name+"?"+new URLSearchParams(params);
const service=document.documentElement.dataset.service;
const headers={"X-Cache-Demo":"1"};

async function checkBackend(){
  if(location.protocol==="file:" || service!=="gpu")return;
  try {
    const res=await fetch(endpoint("variants"),{headers,signal:AbortSignal.timeout(4500)});
    if(!res.ok)throw Error();
    const server=await res.json();
    if(server.grid_side!==16 || !server.gpu || !server.variants?.length || server.gpu==="CPU")throw Error();
    backend=server;
    if(page==="home" && !$("modal").open)enableLive();
  } catch {backend=null}
  showSource();
}
function showSource() {
  $("gpu").hidden=service!=="gpu" || location.protocol==="file:";
  $("gpu").title=backend?"Choose a class and time GPU inference":"Check the GPU connection";
  $("index").classList.toggle("current",page==="results");
}
// Only selecting a recording, opening a file or completing a GPU run changes
// the active data. Navigation and the guided tour share that same selection.
function useRecording(cid) {
  activateRun(recordings.get(cid),"recorded");
}
function activateRun(data,mode,index=0){
  validateRun(data);
  artwork.clear();
  record=data;
  sourceMode=mode;
  sampleIndex=Number.isInteger(index)&&index>=0&&index<data.batch?index:0;
  compareID=null;
  reading=data.rows.at(-1).id;
  methodIndex=ids.indexOf(rowFor("ml_patch")?"ml_patch":reading);
}
function settingsForRun(data){
  return {cid:data.cid,seed:data.seed,cfg:data.cfg,top_k:Number(data.top_k??0),
    temperature:Number(data.temperature??1),batch_size:data.batch,repeats:Number(data.repeats??1)};
}
function extendRun(){openSettings(true)}

// Keep a reload on the same run. The tab owns a single temporary copy, never
// a URL containing images or an upload. A cached page already has its state.
const reloadKey="mind-the-cache:reload:"+location.pathname;
const visitId=Date.now();
function rememberSelection(){
  // The history entry must be stamped while the document is still active.
  const selection={id:visitId,sourceMode,cid:record.cid,sampleIndex,reading,methodIndex};
  try{history.replaceState({selection},"")}catch{/* Some file viewers disable history. */}
}
window.addEventListener("pagehide",event=>{
  if(event.persisted)return;
  try{
    sessionStorage.removeItem(reloadKey);
    if(!isRecording())sessionStorage.setItem(reloadKey,JSON.stringify({id:visitId,record,reading,methodIndex}));
  }catch{/* Some browsers block storage. A large batch may exceed the tab quota. */}
});
function restoreSelection(){
  const saved=history.state?.selection;
  if(!saved)return;
  try{
    if(saved.sourceMode==="recorded")useRecording(saved.cid);
    else{
      const copy=JSON.parse(sessionStorage.getItem(reloadKey));
      sessionStorage.removeItem(reloadKey);
      if(!["live","import"].includes(saved.sourceMode)||copy?.id!==saved.id||copy.record.cid!==saved.cid)return "expired";
      activateRun(copy.record,saved.sourceMode,saved.sampleIndex);
      saved.reading=copy.reading;
      saved.methodIndex=copy.methodIndex;
    }
    if(saved.reading!=="baseline"&&rowFor(saved.reading))reading=saved.reading;
    if(rowFor(ids[saved.methodIndex]))methodIndex=saved.methodIndex;
    return "restored";
  }catch{return "expired"}
}

const isRecording=()=>sourceMode==="recorded";
const showOutput=()=>liveData() && (!isRecording() || ["difference","pairs","retriever"].includes(page));
const visualSource=()=>isRecording()?PORTRAITS[record.cid]:ref().images[sampleIndex];
const photoLabel=()=>esc(runSubject(record))+" · Photo illustration";
const illustrationSource=visualSource;
const illustrationLabel=()=>isRecording()?photoLabel():
  esc(runSubject(record))+" · Baseline output used as illustration";
const runImage=row=>showOutput()?row.images[sampleIndex]:visualSource();
function imageLabel(){
  if(!showOutput())return illustrationLabel();
  return ref().images[sampleIndex].startsWith("data:image/jpeg;")?"Model output · JPEG preview":"Model output";
}
function outputNote(batch){
  return batch>1?"Image 1 is a lossless PNG. Other images are JPEG previews. RGB checks use the original pixels.":
    "Each method shows the image it generated. The animation replays the measured GPU timings.";
}
async function sourceDialog(){
  const status=backend?esc(backend.gpu)+" · "+backend.steps+" steps":"Use one of the six recordings or open a run from your computer.";
  pop("Open or save a run",`
    ${service==="gpu"&&!backend?'<p>The GPU is offline. '+status+'</p>'+btn("retry","Check connection","secondary"):""}
    <h3>Open a saved race</h3>
    <p>Choose a JSON recording. Your file stays in this browser. The replay uses the images and timings stored in the file.</p><input type="file" id="local" accept=".json,application/json">
    <p class="error" id="localNote" role="status"></p>
    ${record?btn("resume","Show last run","solid")+" "+btn("download",ico("save")+"Save run","quiet"):""}
    <div id="legacy"></div>`);
  if($("retry"))$("retry").onclick=async e=>{
    const retry=e.currentTarget;
    await checkBackend();
    if(!retry.isConnected||!$("modal").open)return;
    if(backend)openSettings(false);else sourceDialog();
  };
  if($("download"))$("download").onclick=exportRun;
  if($("resume"))$("resume").onclick=()=>go("race");
  $("local").onchange=async e=>{
    const picker=e.target,input=picker.files[0];
    const current=()=>$("modal").open && $("local")===picker && picker.files[0]===input;
    if(!input)return;
    try{
      if(input.size>50000000)throw Error("Choose a recording smaller than 50 MB.");
      const data=JSON.parse(await input.text());
      if(!current())return;
      if(data.schema==="mind-the-cache.demo-trace.v1"){
        text("localNote","Open this trace with the command mind-the-cache demo followed by its filename. Choose Saved traces on the local server.");
        return;
      }
      activateRun(data,"import");go("race",true);
    }catch(err){if(current())text("localNote",err.message)}
  };
  if(location.protocol!=="file:" && service==="traces"){
    try{
      const list=await (await fetch("api/traces",{signal:AbortSignal.timeout(2500)})).json();
      if(Array.isArray(list)&&$("legacy"))$("legacy").innerHTML=`<a href="./traces">Saved traces and schedule viewer (${list.length})</a>`;
    }catch{/* The standalone page has no trace directory. */}
  }
}

function exportRun(){
  const a=document.createElement("a"),url=URL.createObjectURL(new Blob([JSON.stringify(record)],{type:"application/json"}));
  a.href=url;a.download=`lpd-${record.cid}-seed-${record.seed}.json`;
  a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
}
const aliases={dog:207,puppy:207,retriever:207,cat:281,lighthouse:437,car:817,bird:88,fish:1,
  "scarlet macaw":88,"toco toucan":96,"sea turtle":33,turtle:33,
  butterfly:323,fox:277,airplane:404,apple:948,flower:985,mountain:970,penguin:145,cockatoo:89,
  "sulfur-crested cockatoo":89,"cardigan welsh corgi":264,"cardigan sweater":474};
// Two ImageNet labels differ only by capitalization.
const classLabel=cid=>cid===264?"Cardigan Welsh corgi":cid===474?"Cardigan sweater":cap(STUDY.classes[cid]);
function resolveSubject(input) {
  const raw=input.trim(),s=raw.toLowerCase();
  if(/^\d{1,3}$/.test(s))return +s;
  const exact=STUDY.classes.indexOf(raw);
  if(exact>=0)return exact;
  if(Object.hasOwn(aliases,s))return aliases[s];
  return s==="cardigan"?-1:STUDY.classes.findIndex(t=>t.toLowerCase()===s);
}
function openSettings(nineWay,settings=settingsForRun(record)){
  if(!backend){sourceDialog();return}
  const name=classLabel(settings.cid);
  pop("Time image generation on the GPU",`<div class="settings">
    <label class="field widefield">ImageNet class name or ID (0–999)
    <input list="categories" autocomplete="off" id="prompt" value="${esc(name)}">
    <datalist id="categories">${STUDY.classes.map((_,i)=>`<option value="${esc(classLabel(i))}"></option>`).join("")}</datalist></label>
    ${field("Seed",`<input id="seed" type="number" min="0" max="1000000" value="${settings.seed}">`)}
    ${field("Batch size",options("batch","Batch size",[1,2,4,8,16,24,32,64].map(n=>[n,n]),settings.batch_size))}
    ${field("Guidance",`<input id="cfg" type="number" min="1" max="15" step="0.1" value="${settings.cfg}">`)}
    ${field("Top k",`<input id="topk" type="number" min="0" max="16384" value="${settings.top_k}">`)}
    ${field("Temperature",`<input id="temp" type="number" min="0.5" max="1.5" step="0.1" value="${settings.temperature}">`)}
    ${field("Timed trials",options("reps","Timed trials",[[1,"1"],[3,"3"],[5,"5"]],settings.repeats))}
    </div>
    <p id="classInfo" role="status"></p>
    <p>Choose one of 1,000 ImageNet classes. Every method uses the same class and seed. Guidance strengthens the class signal. Higher temperatures spread probability across more choices. Top k limits the choices to the most likely tokens. Set it to 0 to allow all tokens.</p>
    <div class="row">${btn("run3","Run three",nineWay?"secondary":"solid")}${btn("run9","Run all nine",nineWay?"solid":"secondary")}${btn("newSeed","Random seed","quiet")}${btn("defaultSeed","Default seed","quiet")}</div>`,true);
  function resolve(){
    const id=resolveSubject($("prompt").value);
    text("classInfo",id>=0?`${classLabel(id)} · Class ${id} · ${$("batch").value} image${$("batch").value==="1"?"":"s"} per request. ${outputNote(+$("batch").value)}`:"Choose a class from the list or type a number from 0 to 999.");
    for(const control of ["run3","run9","defaultSeed"]) $(control).disabled=id<0;
    return id;
  }
  $("prompt").oninput=$("batch").oninput=resolve;
  $("newSeed").onclick=()=>{$("seed").value=Math.floor(Math.random()*1000001)};
  $("defaultSeed").onclick=()=>{$("seed").value=defaultSeed(resolve())};
  function values(){
    for(const input of all(".settings input[type=number]")){
      input.required=true;if(!input.reportValidity())return;
    }
    const cid=resolve();if(cid<0)return;
    return {cid,seed:+$("seed").value,cfg:+$("cfg").value,top_k:+$("topk").value,
      temperature:+$("temp").value,batch_size:+$("batch").value,repeats:+$("reps").value};
  }
  for(const id of ["run3","run9"])$(id).onclick=()=>{
    const opts=values();if(!opts)return;
    runGPU(id==="run9",opts);
  };
  resolve();
}

async function* frames(stream) {
  if(!stream)throw Error("No response stream.");
  const reader=stream.getReader(), decoder=new TextDecoder();
  let buffer="";
  try{
    while(true) {
      const {value,done}=await reader.read();
      buffer+=decoder.decode(value,{stream:!done});
      const lines=buffer.split(/\r?\n/);buffer=done?"":lines.pop();
      for(const line of lines)if(line.startsWith("data:"))yield JSON.parse(line.slice(5));
      if(done)break;
    }
  } finally {reader.releaseLock()}
}
function stopRequest(){controller?.abort();controller=null}
// A queued close event from a previous dialog must not abort a newer run.
$("modal").addEventListener("cancel",stopRequest);
$("modal").addEventListener("close",()=>{if(!$("modal").open)stopRequest()});

async function runGPU(allMethods,opts) {
  if(!backend){sourceDialog();return}
  const chosen=allMethods?ids:overviewIDs;
  const sameBatch=opts.cid===record.cid && opts.seed===record.seed && opts.batch_size===record.batch;
  const index=sameBatch?sampleIndex:0;
  stopRequest();
  const ctrl=new AbortController();
  controller=ctrl;
  const timer=setTimeout(()=>ctrl.abort("timeout"),180000);
  pop("Running on the GPU",`<p>${esc(backend.gpu)} · ${esc(classLabel(opts.cid))} · Batch ${opts.batch_size}</p>
    <p>${outputNote(opts.batch_size)}</p>
    <progress id="waiting" max="${chosen.length}" value="0"></progress>
    <p id="progress" role="status">Waiting for the GPU. Each implementation runs alone.</p>
    ${btn("cancel","Cancel","quiet")}`);
  $("cancel").onclick=closePop;
  try{
    const request=async(name,params)=>{
      const r=await fetch(endpoint(name,params),{headers,signal:ctrl.signal});
      if(!r.ok)throw Error("The GPU could not complete this request.");
      return r;
    };
    const {orders,group_sizes}=await (await request("schedule")).json();
    const order=orders[0];
    schedule(group_sizes,order);
    const {cid,...params}=opts;
    const res=await request("race",{prompt:cid,...params,mode:"fair",images:opts.batch_size===1?"all":"thumbs",
      ...(allMethods?{}:{only:chosen.join(",")})});
    const rows=[];
    let meta,complete=false;
    for await(const f of frames(res.body)){
      if(ctrl!==controller)return;
      if(ctrl.signal.aborted)throw Error("Request cancelled.");
      if(f.type==="meta")meta=f;
      if(f.type==="error")throw Error(f.detail);
      if(f.type==="complete"){complete=true;break}
      if(f.kind==="timing")text("progress",`${f.index} of ${chosen.length} · ${methods[f.variant][0]}`);
      if(f.kind!=="timed")continue;
      if(f.images_b64?.length!==1 || (opts.batch_size>1 && f.thumbs_b64?.length!==opts.batch_size))
        throw Error("The GPU returned incomplete images.");
      const images=["data:image/png;base64,"+f.images_b64[0]];
      if(f.thumbs_b64)for(const x of f.thumbs_b64.slice(1))images.push("data:image/jpeg;base64,"+x);
      const info=backend.variants.find(x=>x.id===f.variant);
      rows.push({id:f.variant,total:f.total_ms,marks:f.step_ms,tokens:f.tokens,images,hashes:f.rgb_sha256,
        times:f.runs_ms,fallback:!!info?.fallback,kernel:info?.kernel});
      $("waiting").value=rows.length;
    }
    if(ctrl!==controller)return;
    if(!complete||meta?.class_id!==cid||meta?.base_seed!==opts.seed||meta?.batch_size!==opts.batch_size||
       meta.mode!=="fair"||!["cfg","temperature","top_k"].every(key=>meta.sampling?.[key]===opts[key])||
       rows.length!==chosen.length||!chosen.every(id=>rows.some(row=>row.id===id)))throw Error("The GPU returned an incomplete run.");
    const data={...opts,batch:opts.batch_size,gpu:backend.gpu,format:"cache-race-v2",groups:group_sizes,order,
      orderSource:backend.order_source,model:backend.model,precision:backend.precision,boundary:backend.step_boundary||"legacy",
      created:new Date().toISOString(),rows:rows.sort((a,b)=>ids.indexOf(a.id)-ids.indexOf(b.id))};
    activateRun(data,"live",index);
    controller=null;
    go(allMethods?"nine":"race",true);
  } catch(err) {
    if(ctrl!==controller)return;
    const msg=ctrl.signal.aborted?"The GPU took too long to respond.":err.message;
    pop("Live run unavailable",`<p>${esc(msg)} Your previous run is still selected.</p>
      <div class="row">${btn("instead","Choose a recording","solid")}${btn("try","Adjust settings","secondary")}</div>`);
    $("instead").onclick=gallery;
    $("try").onclick=()=>openSettings(allMethods,opts);
  } finally {
    clearTimeout(timer);if(controller===ctrl)controller=null;
  }
}
