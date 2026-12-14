"use strict";

function cache() {
  const fromRun=liveData();
  const layout=fromRun?schedule(record.groups,record.order):plan;
  const image=runImage(ref());
  let slot=fromRun?layout.offsets[Math.floor(layout.n*0.65)]+1:149;
  const first=layout.when[layout.order[slot-1]];
  screen("Each group needs just two addresses",
    "The cache holds clues from earlier predictions. LPD puts each group in consecutive slots. A range write needs just the start and end. Select a patch to find its slot.",
    `${showOutput()?"Baseline · "+imageLabel():photoLabel()} · ${fromRun?runLabel():"LPD · 16 × 16 patches · 20-step order · H20 write comparison"}`,`
    <div class="split memoryview">
      <div class="picture">${board("space","Choose any patch with the pointer or arrow keys",true)}</div>
      <div class="explain">
        <div class="bar"><h3 id="slotLabel"></h3>${btn("follow","Follow patch","quiet")}</div>
        <div class="slots" id="slots" aria-label="Cache rows in generation order">${range(256).map(i=>`<i title="Slot ${i+1}" data-slot="${i+1}"></i>`).join("")}</div>
        ${key([["past","Stored"],["added","New context"],["active","Marker"],["target","Selected"]])}
        <div class="codepair"><span>Baseline</span><code id="list"></code><span>Range writes</span><code id="slice"></code><span>Search winner</span><code id="merged"></code></div>
        <div id="slotInfo"></div>
      </div>
    </div>`+player(layout.n),btn("why","What is stored?","secondary"));
  $("why").onclick=()=>pop("What does the cache remember?",`<p>At each layer, attention looks for earlier patches relevant to a new prediction. A <strong>key</strong> describes what to match. A <strong>value</strong> carries the information that attention retrieves. The model keeps both in a key–value cache.</p>
  <p>Slot 0 holds the image class. The next 256 slots follow prediction order. Each step writes the previous group as context and the next group as temporary position markers. The blue markers carry location information. Their sampled content arrives at the next step.</p>
  <p>The rows for both groups are consecutive. Giving the GPU one range per group saved 16.5% over listing the same rows in the H20 cache experiment. The shape and timing of the writes change. The positions that attention can read stay the same.</p>`);
  const cells=all("#slots i");
  let last=first;
  const seek=timeline("Step",layout.n,first,n=>{
    last=n;
    const p=layout.order[slot-1], when=layout.when[p], {start,mark,end}=layout.bounds(n);
    drawGrid("space",image,layout,n,{focus:p,fresh:true});
    text("slotLabel",`Patch (${1+(p>>4)}, ${1+p%16}) · Slot ${slot}`);
    cells.forEach((el,i)=>{
      const s=i+1;
      el.className=(s<start?"past":s<mark?"added":s<end?"active":"")+(s===slot?" selected":"");
    });
    const list=(a,b)=>b-a<4?range(b-a).map(i=>a+i).join(","):`${a},…,${b-1}`;
    text("list",`[${list(start,mark)}] + [${list(mark,end)}]`);
    text("slice",`[${start}:${mark}] + [${mark}:${end}]`);
    text("merged",`[${start}:${end}]`);
    const fate=when===layout.n?"The final group needs no later write.":`From step ${when+1} onward, the model can use this patch.`;
    const detail=n<when?`Its marker arrives in step ${when}.`:n===when?when===layout.n?fate:`At step ${n+1}, the model stores its content in place of the marker.`:fate;
    $("slotInfo").innerHTML=result(n<when?"This patch is still ahead.":n===when?"The model predicts this patch now.":`Step ${when} predicted this patch.`,detail);
    text("follow",last===when&&when<layout.n?"See next step":"Find prediction");
  });
  if(chapter>=0){
    const firstSlot=slot;
    let shown=-1;
    chapterFrame=seconds=>{
      const step=Math.min(first+(seconds>=5?1:0),layout.n);
      const phase=seconds>=8?2:seconds>=5?1:0;
      if(phase===shown && last===step && slot===firstSlot)return;
      slot=firstSlot;seek(step);shown=phase;
      if(phase===2){
        $("slotInfo").innerHTML=result("Two ranges replace two lists.",
          "This change alone cut time per image by 16.5% in a separate H20 test.");
      }
    };
  }
  function choose(p){slot=layout.rank[p];seek(layout.when[p])}
  pickCell($("space"),()=>layout.order[slot-1],choose);
  $("slots").onclick=e=>{if(e.target.dataset.slot)choose(layout.order[+e.target.dataset.slot-1])};
  $("follow").onclick=()=>{const n=layout.when[layout.order[slot-1]];seek(last===n?Math.min(layout.n,n+1):n)};
}
function activity() {
  const modes=STUDY.execs;
  screen("Step replay cuts the wait between GPU operations",
    "Eager execution launches operations one at a time. We prepare the sampler once, then record each step as a CUDA graph. Replaying it closes the pale gaps between operations.",
    "NVIDIA H20 · 20 steps · One image per request · Decoder included",`
    <div class="tracebox">
      <div class="bar">${key([["active","GPU busy"],["empty","Idle"]])}${segment("zoom",[["full","Full request"],["detail","First 5 ms"]],"full","Trace window")}</div>
      <div class="traces">
        ${modes.map((m,i)=>`<article><div class="tracehead"><h3>${m.name}</h3><span>${pct(m.util/100)} busy</span><b>${number(m.gaps)} gaps</b></div><canvas id="trace${i}" width="2100" height="80" role="img" aria-label="${m.name} GPU activity"></canvas></article>`).join("")}
        <div id="axis"></div>
      </div>
      <div class="bar after">${btn("play",ico("play")+"Trace","solid")}<small>Blue intensity shows time busy. Gaps exceed 10 µs.</small></div>
      <div class="ribbon">${modes.map(m=>stat(two(m.ms)+" ms",m.name)).join("")}${stat("3.81×","warm speedup","accent")}</div>
      ${result("GPU activity rose from 17% to 26% with preparation and to 86% with replay.","Replay cut gaps longer than 10 µs from 7,615 to three.")}
    </div>`);
  let zoom="full", pos=1;
  function render(t){
    pos=t;
    modes.forEach((m,i)=>{
      const c=$("trace"+i),ctx=c.getContext("2d"), data=m[zoom], total=zoom==="full"?600:500;
      ctx.clearRect(0,0,c.width,c.height);
      ctx.fillStyle="#eff3f9";ctx.fillRect(0,0,c.width,c.height);
      const dx=c.width/total;
      for(let j=0;j<Math.min(t*total,data.length);j++){
        ctx.fillStyle=`rgb(${226-209*data[j]/100} ${235-165*data[j]/100} ${247-56*data[j]/100})`;
        ctx.fillRect(Math.round(j*dx),0,Math.round((j+1)*dx)-Math.round(j*dx),c.height);
      }
      if(t<1){ctx.fillStyle="#e33f4c";ctx.fillRect(t*c.width,0,4,c.height)}
      if(t*total>=data.length){ctx.fillStyle="#193967";ctx.fillRect(data.length*dx-3,0,4,c.height)}
    });
    $("axis").innerHTML=(zoom==="full"?[0,60,120,180,240,300]:[0,1,2,3,4,5]).map(n=>`<span>${n} ms</span>`).join("");
  }
  function playTrace(){
    if(anim){stop();return}
    if(pos===1)pos=0;
    play(pos,1,4800*(1-pos),render,()=>{$("play").innerHTML=ico("again")+"Replay"},$("play"));
  }
  bindSegment("zoom",v=>{stop();zoom=v;render(1)});
  $("play").onclick=playTrace;render(1);if(goAuto&&!reduced.matches)playTrace();
  if(chapter>=0)chapterFrame=seconds=>{
    const view=seconds>=7?"detail":"full";
    if(zoom!==view)$("zoom").querySelector(`[data-opt="${view}"]`).click();
    const progress=Math.min(1,seconds/4.8);
    if(progress!==pos)render(progress);
  };
}

function payback() {
  screen("Step replay wins from the sixth request",
    "Each request makes one image. Preparing and recording GPU operations costs 627 ms up front. Replay then takes 58.66 ms per image. Move the slider to compare total waiting time.",
    "H20 · Setup plus median warm latency × requests · Weights already loaded",`
    <div class="calculator">
      <div class="bar"><label>Requests in sequence <input type="number" id="requestCount" value="4" min="1" max="10000"></label>
        <div class="row presets">${[1,4,6,8,1000].map(n=>btn("n"+n,number(n),"secondary")).join("")}</div></div>
      ${slider("requests",0,1000,0,"Successive single-image requests")}
      ${key([["warmup","One-time setup"],["active","Image generation"]])}
      <div id="costs" class="costs"></div>
      <div id="decision"></div>
    </div>`);
  function update(n){
    n=clamp(Math.round(n)||1,1,10000);$("requestCount").value=n;
    slide("requests",n<=20?(n-1)*20:380+620*Math.log(n/20)/Math.log(500),n+" requests");
    const modes=profile(n), min=Math.min(...modes.map(m=>m.total)),max=Math.max(...modes.map(m=>m.total));
    const winner=modes.find(x=>x.total===min);
    const explanations=["Launch each operation","Reuse buffers and masks","Replay recorded steps"];
    $("costs").innerHTML=modes.map((m,i)=>`<div class="cost ${m===winner?"best":""}"><div class="bar"><h3>${m.name}${m===winner?" · Fastest":""}</h3><b>${ms(m.total)}</b></div>
      <div class="stackbar"><i style="width:${100*m.setup/max}%"></i><i style="width:${100*n*m.ms/max}%"></i></div>
      <small>${explanations[i]} · ${number(m.setup)} ms setup + ${number(n)} × ${two(m.ms)} ms</small></div>`).join("");
    const win=modes[0].total-min;
    $("decision").innerHTML=result(winner.name+" is fastest.", win>0?`Save ${ms(win)} over eager execution. Replay overtakes eager at 4 images and preparation alone at 6.`:
      `Replay costs ${ms(modes[2].setup)} to set up. After that, each image takes just ${two(modes[2].ms)} ms.`);
    all(".presets button").forEach(b=>b.setAttribute("aria-pressed",String(b.id==="n"+n)));
  }
  watch("requests",v=>update(v<=380?1+v/20:20*500**((v-380)/620)));
  $("requestCount").onchange=e=>update(+e.target.value);
  all(".presets button").forEach(b=>b.onclick=()=>update(+b.id.slice(1)));
  update(4);
  if(chapter>=0)chapterFrame=seconds=>{
    const requests=seconds<3.3?1:seconds<6.6?4:8;
    if(+$("requestCount").value!==requests)update(requests);
  };
}

function difference(){
  const data=record,k=sampleIndex;
  const layout=schedule(data.groups,data.order);
  const choices=data.rows.map(r=>r.id).filter(x=>x!=="baseline");
  if(!choices.includes(reading))reading=choices.at(-1);
  const get=id=>data.rows.find(r=>r.id===id);
  const image=runImage(get(reading));
  const delta=compareIDs(get("baseline").tokens[k],get(reading).tokens[k],layout);
  const counts=delta.counts, edges=layout.offsets;
  const start=earliest(counts), N=counts.length;
  screen(start?`The first change appears at step ${start}`:"All 256 tokens match",
    `Red squares mark where ${methods[reading][0]} predicted a different token from the baseline. ${showOutput()?"The map shows the selected method’s output.":"The photo illustrates the positions."} A rounding change can affect later predictions.`,
    `${imageLabel()} · ${runLabel(data)}`,`
    <div class="drift">
      <div class="bar"><div class="row">${options("reading","Compare with baseline",choices.map(id=>[id,methods[id][0]]),reading)}${samplePicker()}</div>
        ${btn("first",start?"First change · "+start:"All match","secondary")}${btn("end","Final step","quiet")}</div>
      <div class="driftbody">
        <div class="driftdata">
          <div class="bignum" id="differenceCount"></div>
          <div class="columns">${range(N).map(i=>`<button data-drift="${i+1}" ${i+1===start?"data-first":""} aria-label="Step ${i+1}, ${counts[i]} of ${edges[i+1]} differ">
           <i style="height:${100*(edges[i+1]-counts[i])/256}%"></i><i style="height:${100*counts[i]/256}%"></i></button>`).join("")}</div>
          <div class="bar axis"><span>Step 1</span><span>Step ${N}</span></div>
          ${key([["past","Matching tokens"],["diff","Changed tokens"]])}
        </div>
        <div id="changes" class="changes">
          <div class="picture" style="width:min(100%,55cqh);aspect-ratio:auto">${board("tokenMap",methods[reading][0]+" · "+imageLabel()+", changed token positions in red")}</div>
        </div>
      </div>
      ${player(N)}
      <div id="changeNote"></div>
    </div>`,link("pairs","Close-up","secondary"));
  $("reading").onchange=e=>{reading=e.target.value;stop();difference()};
  bindSample();
  let lastDrawn=-1;
  const seek=timeline("Step",N,start||N,n=>{
    if(lastDrawn===n)return;
    lastDrawn=loadImage(image).naturalWidth?n:-1;
    const c=counts[n-1];
    $("differenceCount").innerHTML=`<b>${c}</b> of ${edges[n]} ${edges[n]===1?"token":"tokens"} ${c===1?"differs":"differ"}`;
    all("[data-drift]").forEach((b,i)=>{b.className=i+1===n?"here":i+1<n?"":"future"});
    const marks=delta.changed.filter(p=>layout.when[p]<=n);
    drawGrid("tokenMap",image,layout,n,{marks});
    $("changeNote").innerHTML=result(n===N?"Run results":!c?"All tokens so far match.":n===start?"The first disagreement.":`${edges[n]-c} positions still match.`,
      n===N?equality(get(reading),k,data):n===start?"Red marks the first changed positions.":"Each token represents one patch. It can affect pixels beyond that patch.");
  },{rate:220});
  all("[data-drift]").forEach(b=>b.onclick=()=>seek(+b.dataset.drift));
  $("first").onclick=()=>seek(start||N);$("end").onclick=()=>seek(N);
  if(chapter>=0)chapterFrame=seconds=>{
    const first=Math.max(1,(start||N)-6);
    const step=Math.round(playbackValue(first,N,7800,seconds*1000));
    if(lastDrawn!==step)seek(step);
  };
  if(goAuto&&start&&!reduced.matches){seek(Math.max(1,start-6));$("play").click()}
}

// Both inspectors take their pixels, token positions and timings from one run.
function inspectRunPair(row,name=methods[row.id][0]){
  const source=ref(), k=sampleIndex;
  const layout=schedule(record.groups,record.order);
  const comparison=compareIDs(source.tokens[k],row.tokens[k],layout);
  const unit=record.batch>1?" per batch":"";
  inspectPair({
    layout,changed:comparison.changed,first:earliest(comparison.counts),
    image:source.images[k],other:row.images[k],name,
    tokenIDs:p=>`Baseline ${source.tokens[k][p]} · ${name} ${row.tokens[k][p]}`,
    summary:result(`Baseline ${two(source.total)} ms vs. ${name} ${two(row.total)} ms${unit}.`,equality(row,k))
  });
}

function pairs(){
  const choices=record.rows.filter(row=>row.id!=="baseline");
  if(!choices.some(row=>row.id===reading))reading=choices.at(-1).id;
  screen("Close-up · "+esc(runSubject(record)),
    "Select a patch in either image to magnify both outputs. Red shading marks different token IDs. RGB checks compare the original pixels.",
    imageLabel()+" · "+runLabel(),
    comparisonView(`<div class="row">${options("reader","Compare with baseline",choices.map(({id})=>[id,methods[id][0]]),reading)}${samplePicker()}</div>`),
    link("difference","First change","secondary"));
  bindSample();
  $("reader").onchange=e=>{reading=e.target.value;inspectRunPair(rowFor(reading))};
  inspectRunPair(rowFor(reading));
}

// The nine-way race measures one split reader. Tuned tiles and two kernels
// exist only in the independent L40S experiment, never in the selected run.
const splitID="split_unified_fixed";
function splitAttention(){
  const row=rowFor(splitID);
  const title="Split attention · "+esc(runSubject(record));
  const studyButton=btn("openStudy","Three variants on L40S","secondary");
  if(!row){
    const action=backend?btn("runSplit",ico("chip")+"Run all nine","solid"):
      link("runs","Choose a recording","solid");
    screen(title,"This run did not include split attention.",runLabel(),
      `<div class="splitMissing"><h2>${record.rows.length} methods in this run</h2>
      <p>Compare the methods you timed, or ${backend?"run all nine methods to include fixed tiles":"open a nine-method recording to inspect fixed tiles"}.</p>
      <div class="row">${link("pairs","Compare methods","secondary")}${action}</div></div>`,studyButton);
    if(backend)$("runSplit").onclick=extendRun;
  }else{
    reading=splitID;
    screen(title,row.fallback?
      "The GPU used library attention for this run. Red squares mark token IDs that differ from the baseline.":
      "One kernel reads the cache in fixed-size tiles. Red squares mark tokens that differ from the baseline. Select a patch to compare both outputs.",
      imageLabel()+" · "+runLabel(),
      comparisonView(`<div class="row">${link("difference","First difference","secondary")}${samplePicker()}</div>`),
      studyButton);
    bindSample();
    inspectRunPair(row,row.fallback?"Library fallback":"Fixed tiles");
  }
  $("openStudy").onclick=splitStudy;
}

const splitReaders=["Baseline",...STUDY.samples.slice(1).map(row=>row.name)];
function splitStudy(){
  const [baseline,...readers]=STUDY.samples;
  // The published maps are final spatial masks. Their first-change steps
  // were measured separately, so do not infer them from a tour schedule.
  const changed=[...new Set(readers.flatMap(r=>r.changed))].sort((a,b)=>a-b);
  const details=[
    "One kernel uses the same tile size for every group.",
    "One kernel uses a tile size tuned to each group shape.",
    "Two kernels read earlier patches and new positions separately."
  ];
  screen("L40S study · Golden retriever",
    "In this separate experiment, all three readers started from the same input. Red squares mark different token IDs from the baseline. Select a patch to check it across all three maps.",
    "Golden retriever · Class 207 · Seed 0 · L40S · 20 steps · Median of five timing blocks",
    `<div class="pairsbox studyMaps">
      <div class="bar"><b>Baseline · ${baseline.clock.at(-1)} ms</b>${key([["past","Matches"],["diff","Differs"]])}</div>
      <div class="readerMaps">${readers.map((row,i)=>`<article>
        <div><h3>${row.name} · ${row.clock.at(-1)} ms</h3><p>${details[i]}</p></div>
        ${board("map"+i,row.name+", compare a token with the baseline",true)}
        <div><strong>${row.changed.length} of 256 differ</strong><p>First change at step ${row.first}</p></div>
      </article>`).join("")}</div>
      ${patchControls()}
      <div id="outcome" aria-live="polite"></div>
    </div>`,btn("backToRun","Back to selected run","secondary"),"splitStudy");
  $("backToRun").onclick=()=>go("retriever");
  browsePatches(changed,readers.map((_,i)=>"map"+i),(picked,position)=>{
    const statuses=readers.map((row,i)=>{
      const ctx=$("map"+i).getContext("2d");
      ctx.clearRect(0,0,640,640);
      for(let p=0;p<256;p++){
        ctx.fillStyle=row.changed.includes(p)?"#df4645":"#d9e5f7";
        ctx.fillRect((p%16)*40+1,(p>>4)*40+1,38,38);
      }
      ctx.strokeStyle="#091e3c";ctx.lineWidth=6;
      ctx.strokeRect((picked%16)*40+2,(picked>>4)*40+2,36,36);
      return row.name+" "+(row.changed.includes(picked)?"differ":"match");
    });
    $("outcome").innerHTML=result(position,statuses.join(" · "));
  });
}

function patchControls(){
  return `<div class="transport patchPicker">${btn("previousPatch","Previous","secondary")}${slider("patchChoice",1,256,1,"Inspect a patch")}<b id="patchIndex"></b>${btn("nextPatch","Next change","solid")}</div>`;
}
function comparisonView(controls){
  return `<div class="pairsbox">
    <div class="bar">${controls}<label><input id="showMarks" type="checkbox" checked> Mark changes</label></div>
    <div class="pairvisual outputs">
      <div class="paired">${board("pairA","Baseline, select a patch",true)}<b id="firstName">Baseline</b></div>
      <div class="paired">${board("pairB","Comparison, select a patch",true)}<b id="secondName"></b></div>
      <div class="magnified">
        <div class="zooms">
          <canvas id="zoomA" width="300" height="300" role="img" aria-label="Baseline, magnified 3 × 3 area"></canvas>
          <canvas id="zoomB" width="300" height="300" role="img" aria-label="Comparison, magnified 3 × 3 area"></canvas>
        </div>
        <div id="pairStats" aria-live="polite"></div>
      </div>
    </div>
    ${patchControls()}
    <div id="outcome"></div>
  </div>`;
}
function inspectPair({layout,changed,first,tokenIDs,summary,image,other,name}){
  text("secondName",name);
  $("pairB").setAttribute("aria-label",name+", select a patch");
  $("zoomB").setAttribute("aria-label",name+", magnified 3 × 3 area");
  $("outcome").innerHTML=summary;
  browsePatches(changed,["pairA","pairB"],(picked,position,status)=>{
    const marks=$("showMarks").checked?changed:[];
    drawGrid("pairA",image,layout,layout.n,{focus:picked,marks});
    magnify("zoomA",image,picked);
    drawGrid("pairB",other,layout,layout.n,{focus:picked,marks});
    magnify("zoomB",other,picked);
    $("pairStats").innerHTML=`<strong>${changed.length} of 256 tokens ${changed.length===1?"differs":"differ"}</strong>
      <p>${first?"First change at step "+first+".":"All token IDs match."}<br>${position} · ${status}
      <br>${tokenIDs(picked)}</p>`;
  });
  $("showMarks").onchange=currentDraw;
}

function browsePatches(changed,boards,render){
  const sequence=changed.length?changed:range(256);
  let picked=sequence[0];
  const sliderEl=$("patchChoice");
  sliderEl.setAttribute("aria-label",changed.length?"Browse changed tokens":"Browse matching tokens");
  sliderEl.max=Math.max(2,sequence.length);
  sliderEl.disabled=sequence.length<2;
  text("previousPatch",changed.length?"Prev. change":"Prev. patch");
  text("nextPatch",changed.length?"Next change":"Next patch");
  function draw(){
    const index=sequence.indexOf(picked);
    const status=changed.includes(picked)?"differs":"matches";
    const position=`Row ${1+(picked>>4)}, column ${1+picked%16}`;
    text("patchIndex",index<0?"Match":`${index+1} / ${sequence.length}`);
    slide("patchChoice",Math.max(1,index+1),position+", "+status);
    for(const id of ["previousPatch","nextPatch"])$(id).disabled=sequence.length===1&&index===0;
    render(picked,position,status);
  }
  function choose(p){picked=p;draw()}
  function move(delta){
    const i=sequence.indexOf(picked);
    choose(sequence[i<0?(delta>0?0:sequence.length-1):(i+delta+sequence.length)%sequence.length]);
  }
  for(const id of boards)pickCell($(id),()=>picked,choose);
  $("nextPatch").onclick=()=>move(1);
  $("previousPatch").onclick=()=>move(-1);
  watch("patchChoice",n=>choose(sequence[n-1]));
  currentDraw=draw;
  draw();
}
