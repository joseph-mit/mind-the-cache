"use strict";
// A centered rule marks equal performance. All bars in a view share a scale.
function timeGap(delta,limit,lessIsBetter=true){
  const label=delta===0?"0%":(delta<0?"−":"+")+pct(Math.abs(delta));
  const fill=delta===0?"":(delta<0)===lessIsBetter?"quicker":"slower";
  return `<span class="gapChart ${fill}"><span aria-hidden="true"><i style="width:${50*Math.abs(delta)/limit}%;${delta<0?"right":"left"}:50%"></i></span><b>${label}</b></span>`;
}

// Keep the selected controls in sync without generating a click during a tour.
function exploreSelection(id,value){
  for(const button of $(id).children)button.setAttribute("aria-pressed",String(button.dataset.opt===String(value)));
}

function throughput(){
  const data=STUDY.throughput;
  const batches=[1,64];
  const order=ids.slice().sort((a,b)=>data[a][1].mean_ms-data[b][1].mean_ms);
  const speed=n=>two(data.baseline[n].mean_ms/data.ml_patch[n].mean_ms)+"×";
  screen("The search winner leads at both batch sizes",
    "A batch is a group of images the GPU works on together. We time 32 steps to sample a grid of tokens for each image. The clock stops before decoding those tokens into pixels.",
    "H20 · 32 steps · 5 warmups and 30 trials · Sampling only",`
    <div class="batchStudy">
      <div class="bar">
        ${segment("batchMode",[["rate","Grids per second"],["time","Batch time (ms)"]],"rate","Sampling metric")}
        <span id="rateGuide" aria-live="polite"></span>
      </div>
      <table class="batchTable" aria-label="Sampling speed at two batch sizes">
        <thead><tr><th scope="col">Method</th>${batches.map(n=>`<th scope="col"><span class="batchValues"><span>${n===1?"1 image":"64 images"}</span><span>vs. baseline</span></span></th>`).join("")}</tr></thead>
        <tbody id="batchRates"></tbody>
      </table>
      ${result("The search winner (ML patch) leads at both sizes.",
        `Its speedup over the baseline shrinks from ${speed(1)} for one image to ${speed(64)} for 64.`)}
    </div>`,link("sweep","More batch sizes →","secondary"));

  function show(mode){
    const time=mode==="time";
    text("rateGuide",time?"Lower is faster":"Higher is faster");
    $("batchRates").innerHTML=order.map(id=>`
      <tr class="${id==="ml_patch"?"batchBest":id==="baseline"?"batchRef":""}">
        <th scope="row">${methods[id][0]}</th>
        ${batches.map(n=>{
          const metric=time?"mean_ms":"imgs_per_sec";
          const value=data[id][n][metric],delta=value/data.baseline[n][metric]-1;
          return `<td><span class="batchValues"><span>${time?value.toFixed(1):two(value)}</span>${timeGap(delta,time ? .90 : .65,time)}</span></td>`;
        }).join("")}
      </tr>`).join("");
  }
  bindSegment("batchMode",show);
  show("rate");
  if(chapter>=0){
    let phase="rate";
    chapterFrame=seconds=>{
      const mode=seconds<5?"rate":"time";
      if(mode===phase)return;
      phase=mode;
      exploreSelection("batchMode",mode);
      show(mode);
    };
  }
}

function sweep(){
  const rows=Object.entries(STUDY.readers);
  const change=n=>pct(Math.abs(STUDY.readers[n][1]/STUDY.readers[n][0]-1));
  screen("Direct reading overtakes fusion at batch 24",
    "The direct reader loads values from memory. The fused reader computes them as it goes. Compare both with standard PyTorch in a separate 20-step test that includes decoding.",
    "LPD · H20 · 20 steps · Median time per decoded image across 7 blocks",`
    <div class="batchStudy">
      <div class="bar">
        ${segment("sweepMode",[["ms","ms per image"],["relative","% vs. PyTorch"]],"ms","Time per decoded image")}
        <span>Lower is faster</span>
      </div>
      <table class="sweepTable" aria-label="Median time per decoded image and the change in time from direct to fused attention">
        <thead><tr><th scope="col">Batch</th><th scope="col">PyTorch</th><th scope="col">Direct</th><th scope="col">Fused</th><th scope="col">Fused vs. direct</th></tr></thead>
        <tbody id="sweepRows" aria-live="polite"></tbody>
      </table>
      ${result("Fusion wins at batch 1. PyTorch wins at all six larger sizes tested.",
        `Compared with direct reading, fusion takes ${change(16)} less time at batch 16 and ${change(24)} more at batch 24.`)}
    </div>`,link("transfer","Compare GPUs →","secondary"));
  function show(mode){
    $("sweepRows").innerHTML=rows.map(([n,[direct,fused,torch]])=>{
      const best=Math.min(direct,fused,torch);
      return `<tr><th scope="row">${n}</th>${[torch,direct,fused].map(t=>{
        const delta=t/torch-1;
        const label=mode==="ms"?two(t):delta===0?"0%":(delta<0?"−":"+")+pct(Math.abs(delta));
        return `<td class="${t===best?"batchBest":""}">${label}</td>`;
      }).join("")}<td>${timeGap(fused/direct-1,.23)}</td></tr>`;
    }).join("");
  }
  bindSegment("sweepMode",show);
  show("ms");
}


function transfer(){
  let batch=chapter>=0?16:24, model="LPD", device="H20";
  screen("Fusion was faster in 7 of 8 settings",
    "Direct reading loads temporary values from memory. Fusion computes them inside attention. RandAR is a second image generator that predicts patches in random order.",
    "Time per decoded image · 20-step LPD · 88-step RandAR · Matched inputs within each pair",`
    <div class="comparison">
      <div class="bar filters">${segment("generator",[["LPD","LPD"],["RandAR","RandAR"]],model,"Generator")}
        ${segment("device",[["H20","H20"],["A100","A100"]],device,"GPU")}
        ${segment("batchPick",[[16,"Batch 16"],[24,"Batch 24"]],batch,"Images per batch")}</div>
      <div class="split decision">
        <div class="explain"><p id="currentSetting"></p><div id="kernelRates"></div><div id="kernelDelta"></div></div>
        <div class="matrix" id="matrix"></div>
      </div>
      <div id="readerNote" aria-live="polite"></div>
    </div>`,link("sweep","All seven batches","secondary"));
  const pairs=[["LPD","H20"],["LPD","A100"],["RandAR","H20"],["RandAR","A100"]];
  $("matrix").innerHTML=`<div class="matrixhead"><span>Fusion vs. direct</span><span>Batch 16</span><span>Batch 24</span></div>`+
    pairs.map(([m,d])=>
      `<div><span>${m} · ${perImage(m,d,16).device}</span>${[16,24].map(b=>{
        const s=perImage(m,d,b).save;
        return `<button class="${s>0?"cool":"hot"}" aria-label="${m} on ${d}, batch ${b}, ${pct(Math.abs(s))} ${s>0?"less":"more"} time with fusion" data-case="${m},${d},${b}">${s>0?"−":"+"}${pct(Math.abs(s))}</button>`;
      }).join("")}</div>`).join("")+key([["past","Less time"],["diff","More time"]]);
  const cells=all("[data-case]");
  function draw(){
    const item=perImage(model,device,batch),{a,f,save}=item;
    text("currentSetting",`${model} on ${item.device} · ${batch} images per batch`);
    $("kernelRates").innerHTML=[["Direct",a],["Fused",f]].map(([label,time])=>`
      <div class="measure"><div class="bar"><strong>${label}</strong><b>${two(time)} ms</b></div>
      <div class="line"><i class="${time===Math.min(a,f)?"active":"past"}" style="width:${100*time/Math.max(a,f)}%"></i></div></div>`).join("");
    $("kernelDelta").innerHTML=`<h2 class="${save<0?"red":"blue"}">Fusion took ${pct(Math.abs(save))} ${save>0?"less":"more"} time</h2>`;
    for(const cell of cells)cell.setAttribute("aria-pressed",String(cell.dataset.case===[model,device,batch].join(",")));
    const other=batch===16?24:16;
    const otherGain=perImage(model,device,other).save;
    if(model==="LPD" && device==="H20"){
      $("readerNote").innerHTML=result(`PyTorch beat both at ${two(STUDY.readers[batch][2])} ms per image.`,
        "Fusion beat direct reading at 16 and lost to it at 24, the next batch size tested.");
    }else{
      $("readerNote").innerHTML=result(`Fusion saved ${two(a-f)} ms per image on ${item.device}.`,
        `It saved ${pct(otherGain)} at batch ${other} too.`+
        (model==="RandAR"&&device==="A100"?" In a separate test, fusion failed 26 of 2,112 accuracy checks.":""));
    }
  }
  function selectReader(m,d,n){
    model=m;device=d;batch=+n;
    exploreSelection("generator",model);
    exploreSelection("device",device);
    exploreSelection("batchPick",batch);
    draw();
  }
  for(const cell of cells)cell.onclick=()=>selectReader(...cell.dataset.case.split(","));
  bindSegment("generator",v=>{model=v;draw()});bindSegment("device",v=>{device=v;draw()});bindSegment("batchPick",v=>{batch=+v;draw()});draw();
  if(chapter>=0){
    let phase=0;
    chapterFrame=seconds=>{
      const next=seconds<3.2?0:seconds<6.8?1:2;
      if(phase===next)return;
      phase=next;
      selectReader("LPD",phase===2?"A100":"H20",phase===0?16:24);
    };
  }
}

function tile(){
  let batch=24,n=32;
  screen("One extra row doubled the tile",
    "The GPU handles rows in blocks called tiles. Packing moves the 20 position markers together for a calculation, then puts the results back. Switch from 32 to 33 rows.",
    "H20 · One synthetic attention layer · 11 paired trials per setting · Layer times in microseconds",`
    <div class="tilebox">
      <div class="bar">
        <div class="row"><strong>Rows</strong>${segment("rowChoice",[31,32,33,40].map(n=>[n,n]),n,"Active rows")}</div>
        <div class="row"><strong>Batch</strong>${segment("batchChoice",[16,24,32].map(n=>[n,n]),batch,"Images per batch")}</div>
      </div>
      <div class="split">
        <div class="tilemap"><h3 id="tileTitle"></h3><div id="rowMap" aria-hidden="true"></div>
          <h3>Packed markers · 20 of 32 rows</h3><div id="packedMap" aria-hidden="true">${range(32).map(i=>`<i class="${i<20?"active":"empty"}"></i>`).join("")}</div>
          ${key([["past","Context"],["active","Marker"],["empty","Padding"]])}</div>
        <div class="explain" aria-live="polite"><div id="tileSave"></div><div id="layer"></div></div>
      </div>
      <div id="tileNote"></div>
    </div>`);
  function row(count){return STUDY.tiles.find(a=>a.batch===batch && a.n===count)}
  function draw(){
    const x=row(n);
    text("tileTitle",`Attention · ${n} of ${x.height} rows`);
    $("rowMap").innerHTML=range(x.height).map(i=>`<i class="${i<n-20?"past":i<n?"active":"empty"}"></i>`).join("");
    $("tileSave").innerHTML=stat(Math.abs(x.gain).toFixed(Math.abs(x.gain)<.1?2:1)+"%",x.gain>0?"less time with packing":"more time with packing",x.gain>0?"blue":"red");
    $("layer").innerHTML=`<div class="stats">${stat(x.median.current.toFixed(1)+" µs","Original")+stat(x.median.compact.toFixed(1)+" µs","Packed")}</div><p>Packing was faster in ${x.wins} of 11 trials.</p>`;
    const change=batch===16?"Packing barely changed the time at 32 rows.":`At 32 rows, packing saved ${row(32).gain.toFixed(1)}%.`;
    $("tileNote").innerHTML=result(`${change} At 33, it cost ${Math.abs(row(33).gain).toFixed(1)}%.`,
      n<=32?"Row 33 forces attention to use 64 rows. The packed calculation still uses 32.":"Moving the results back adds work. With 33 or 40 rows, packing slowed the layer in 65 of 66 trials across batches.");
  }
  bindSegment("batchChoice",v=>{batch=+v;draw()});bindSegment("rowChoice",v=>{n=+v;draw()});draw();
  if(chapter>=0){
    let phase=32;
    chapterFrame=seconds=>{
      const rows=seconds<4.5?32:33;
      if(phase===rows)return;
      phase=n=rows;
      exploreSelection("rowChoice",n);
      draw();
    };
  }
}

function context(){
  const ranks=regrouped, data=STUDY.regroup;
  const counts=p=>ranks.map(x=>x.bounds(x.when[p]).prior);
  let rank=plan.order.findIndex(p=>{
    const [small,large]=counts(p);
    return large-small===17;
  })+1 || 80;
  const gainExample=rank;
  if(chapter>=0)rank=plan.order.findIndex(p=>{
    const [small,large]=counts(p);
    return small-large===17;
  })+1 || gainExample;
  screen("Regrouping changed the clues for 213 of 256 patches",
    "Each patch can use clues from earlier groups. We kept the patch order and the total number of attention pairs fixed. Pick a patch to see which clues changed.",
    `${illustrationLabel()} · H20 · 20 groups · 64,969 attention pairs each · 50,000 paired images`,`
    <div class="contextbox">
      <div class="twogrids">${ranks.map((_,i)=>`<div><h3>${i?"Large":"Small"} groups first</h3>
      ${board("context"+i,"Select a patch to compare visible context",true)}<b id="prior${i}"></b></div>`).join("")}</div>
      ${key([["target","Target"],["extraClue","Extra context"],["empty","Hidden"]])}
      <div class="transport"><b id="target"></b>${slider("targetRank",1,256,rank,"Prediction number")}<b id="gain" aria-live="polite"></b></div>
      ${result("Changing 2.1% of links hurt image quality.","With large groups first, FID rose from 3.510 to 3.913 (lower is better). The two schedules took about the same time.")}
    </div>`,btn("score","Quality and timing","secondary"));
  function draw(r){
    rank=r;
    const p=plan.order[r-1],priors=counts(p);
    const delta=Math.abs(priors[1]-priors[0]);
    slide("targetRank",rank);text("target","Patch "+r);
    text("gain",delta?delta+(delta===1?" link differs":" links differ"):"Same context");
    const src=illustrationSource(),im=loadImage(src);
    priors.forEach((n,i)=>{
      text("prior"+i,n+" earlier "+(n===1?"patch":"patches"));
      drawGrid("context"+i,src,plan,0,{focus:p});
      if(!im.naturalWidth)return;
      const ctx=$("context"+i).getContext("2d"),crop=squareCrop(im),d=crop.size/16;
      for(let pos=0;pos<n;pos++){
        const loc=plan.order[pos],x=loc%16,y=loc>>4;
        ctx.drawImage(im,crop.x+x*d,crop.y+y*d,d,d,x*40,y*40,40,40);
        if(pos>=priors[1-i]){ctx.strokeStyle="#1693ff";ctx.lineWidth=5;ctx.strokeRect(x*40+3,y*40+3,34,34)}
      }
    });
  }
  $("score").onclick=()=>pop("Same attention count, different context",`<p>The picture illustrates which earlier patches each prediction can use. Regrouping replaced 645 of 30,738 links. ${data.more} predictions gained context and ${data.fewer} lost it.</p><p>Fréchet Inception Distance (FID) compares generated images with real images using features from a classifier. Lower scores mean a closer match. Across 50,000 image pairs, FID rose by 0.403 (95% interval 0.328 to 0.476).</p><p>Time rose from 220.71 to 221.26 ms. The paired difference of 0.54 ms has a 95% interval from −0.51 to 1.15 ms.</p>`);
  for(const i of [0,1])pickCell($("context"+i),()=>plan.order[rank-1],p=>draw(plan.rank[p]));
  watch("targetRank",draw);currentDraw=()=>draw(rank);draw(rank);
  if(chapter>=0){
    // Two predictions with 17 links changing in opposite directions.
    const lossExample=rank;
    let phase=lossExample;
    chapterFrame=seconds=>{
      const example=seconds<5?lossExample:gainExample;
      if(phase===example)return;
      phase=example;
      draw(example);
    };
  }
}

function budget(){
  let n=217,policy="range_ms";
  screen("A faster cache made room for four more steps",
    "In 217 ms, released LPD fit 20 steps and our revised cache fit 24. Drag the time limit to compare scores. Lower FID means a closer match to real images.",
    "H20 · Replay off · One image · Guidance 4.8 · 30 timing blocks · 50,000 images per quality estimate",`
    <div class="calculator">
      <div class="bar"><h2 id="deadline"></h2>${segment("policy",[["range_ms","Revised cache"],["released","Released LPD"]],policy,"Cache implementation")}</div>
      ${slider("limit",100,360,n,"Time limit in milliseconds")}
      <div class="budgetrows" id="budgets"></div>
      <div id="budgetResult" aria-live="polite"></div>
    </div>`);
  function draw(){
    const rows=STUDY.sweep;
    slide("limit",n,n+" milliseconds");text("deadline",n+" ms");
    const feasible=rows.filter(r=>r[policy]<=n),max=feasible.at(-1);
    const pick=feasible.slice().sort((a,b)=>a.reported_fid-b.reported_fid)[0];
    $("budgets").innerHTML=`<div><b>Steps</b><span>Time per image</span><b>FID ↓</b></div>`+rows.map(r=>`<div class="${r===pick?"champ":""}"><b>${r.steps}</b><div class="hbar"><i style="width:${r[policy]/3.6}%" class="${r[policy]>n?"late":""}"></i><u style="left:${n/3.6}%"></u><b>${two(r[policy])} ms</b></div><b>${r.reported_fid.toFixed(4)}</b></div>`).join("");
    let title="No tested schedule fits.",detail=`The fastest takes ${two(rows[0][policy])} ms for 16 steps.`;
    if(pick){
      title=max===pick?`${pick.steps} steps gave the lowest estimated FID within budget.`:`${max.steps} steps fit. The lowest estimated FID came at ${pick.steps}.`;
      detail=max.steps===24?"Extra steps didn’t improve the score here. The difference is small.":max.steps===16?"Raise the limit to "+Math.ceil(rows[1][policy])+" ms to fit 20 steps.":"More steps don’t guarantee better images. The scores at 20 and 24 steps were close.";
    }
    $("budgetResult").innerHTML=result(title,detail);
  }
  watch("limit",v=>{n=v;draw()});bindSegment("policy",v=>{policy=v;draw()});draw();
}

function search(){
  screen("Three searches found the same two edits",
    "GPT-6.1 Sol combined adjacent writes and kept group sizes on the CPU. Time per image fell 9.5% relative to the best of eight handwritten programs. On new inputs the savings were 8.0% at 20 steps and 10.1% at 32.",
    "H20 · Follow-up with GPT-6 Astra and GPT-6.1 Sol · Five searches per model and condition · Rounds 2 and 3",`
    <div class="calculator">
      <div class="bar"><h3>Follow-up · Did feedback help later edits pass?</h3>${segment("modelPick",[["both","Both"],["astra","Astra"],["sol","Sol"]],"both","Search model")}</div>
      ${key([["active","Passed validation"],["slash","Failed checks"]])}
      <div class="feedbackRows" id="feedbackRows"></div>
      <div id="searchResult" aria-live="polite"></div>
    </div>`,btn("winner","Search details","secondary"));
  function draw(choice){
    const trials=[["blind","No feedback"],["correctness","Check results"],["feedback","Checks and times"]].map(([k,label])=>{
      const models=STUDY.rounds[k];
      const flags=(choice==="both"?[models.astra,models.sol]:[models[choice]]).flatMap(runs=>runs.flatMap(run=>run.slice(1).flat()));
      return {label,flags,count:flags.filter(Boolean).length};
    });
    $("feedbackRows").innerHTML=trials.map(({label,flags,count})=>
      `<article><div class="bar"><h3>${label}</h3><b>${count} of ${flags.length} passed</b></div>
        <div class="flags" aria-hidden="true">${flags.map(pass=>`<i class="${pass?"active":"slash"}"></i>`).join("")}</div></article>`).join("");
    const [blind,checks,times]=trials;
    const who=choice==="both"?"both models":cap(choice);
    $("searchResult").innerHTML=result(`For ${who}, feedback raised the pass rate from ${blind.count} to ${checks.count} out of ${blind.flags.length}.`,
      `With timings, all ${times.count} passed. Timings gave no consistent extra speedup.`);
  }
  $("winner").onclick=()=>pop("From search to validation",`<p>On an H20, the median of three searches fell from 158.98 ms for the best of eight handwritten choices to 143.83 ms for whole-program search. Each request generated one image in 20 steps. GPT-6.1 Sol proposed edits across three functions in the sampler. Combining writes reduced the number of GPU operations. Keeping group sizes on the CPU avoided waits for GPU values.</p><p>On new classes and patch orders, time per decoded image fell from 42.95 to 39.51 ms at 20 steps and from 65.89 to 59.22 ms at 32 steps. Both comparisons use batches of four.</p><p>The follow-up started from one winner. Each square represents a proposed edit after the first round. Validation checked that the code ran and met numerical limits. Across 30 searches, 22 selected another change. Of those, 21 replayed the image decoder.</p>`);
  bindSegment("modelPick",draw);draw("both");
  if(chapter>=0){
    let phase=-1;
    chapterFrame=seconds=>{
      const next=seconds<3?0:seconds<6.5?1:2;
      if(phase===next)return;
      phase=next;
      const rows=$("feedbackRows").children;
      for(let i=0;i<rows.length;i++){
        rows[i].style.color=i===phase?"var(--blue)":"";
        rows[i].style.boxShadow=i===phase?"-4px 0 var(--blue)":"";
        rows[i].style.paddingLeft="10px";
      }
    };
  }
}
