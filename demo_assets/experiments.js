"use strict";

function cache() {
  const fromRun=liveData();
  const layout=fromRun?schedule(record.groups,record.order):plan;
  const image=visualSource();
  let slot=fromRun?layout.offsets[Math.floor(layout.n*0.65)]+1:149;
  const first=layout.when[layout.order[slot-1]];
  screen("Each group needs just two addresses",
    "LPD stores patches in prediction order. Even distant patches sit together in memory. We give the GPU the start and end of each group. Select a patch to follow it.",
    fromRun?(illustrated()?"Photo illustration · "+runLabel():runLabel()):"LPD · 16 × 16 patches · 20-step order · H20 write comparison",`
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
      ${result("GPU activity rose from 17% to 86%.","Replay is 2.58× as fast as the prepared sampler. Together, preparation and replay deliver 3.81× over eager execution.")}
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

function difference(photo=illustrated()){
  const data=record,k=sampleIndex;
  const layout=schedule(data.groups,data.order);
  const choices=data.rows.map(r=>r.id).filter(x=>x!=="baseline");
  if(!choices.includes(reading))reading=choices.at(-1);
  const get=id=>data.rows.find(r=>r.id===id);
  const delta=compareIDs(get("baseline").tokens[k],get(reading).tokens[k],layout);
  const counts=delta.counts, edges=layout.offsets;
  const start=earliest(counts), N=counts.length;
  const label=esc(runSubject(data));
  const explanation=()=>photo?
    "On this photograph, red squares mark where "+methods[reading][0]+" differed from the baseline. A rounding change can alter one token and influence later predictions.":
    reading==="fused_reader"?"These are the GPU outputs. The fused reader changes how the GPU computes attention. Rounding can change one predicted patch, which later predictions use as a clue.":"Compare the GPU outputs at the same step. Each red square marks a changed token that can influence later predictions.";
  screen(start?`${label} · The first change appears at step ${start}`:`${label} · All 256 tokens match`,
    explanation(),
    runLabel(data),`
    <div class="drift">
      <div class="bar"><div class="row">${options("reading","Compare with baseline",choices.map(id=>[id,methods[id][0]]),reading)}${data===record?samplePicker():""}</div>
        ${btn("first",start?"First change · "+start:"All match","secondary")}${btn("end","Final step","quiet")}</div>
      <div class="driftbody">
        <div class="driftdata">
          <div class="bignum" id="differenceCount"></div>
          <div class="columns">${range(N).map(i=>`<button data-drift="${i+1}" ${i+1===start?"data-first":""} aria-label="Step ${i+1}, ${counts[i]} of ${edges[i+1]} differ">
           <i style="height:${100*(edges[i+1]-counts[i])/256}%"></i><i style="height:${100*counts[i]/256}%"></i></button>`).join("")}</div>
          <div class="bar axis"><span>Step 1</span><span>Step ${N}</span></div>
          ${key([["past","Matching tokens"],["diff","Changed tokens"]])}
        </div>
        <div id="changes" class="changes"></div>
      </div>
      ${player(N)}
      <div id="changeNote"></div>
    </div>`,`<div class="row">${illustrated()?segment("pictureMode",[["photo","Photo map"],["output","See generated image"]],photo?"photo":"output","Image source"):""}${link("pairs",illustrated()?"Close-up":"GPU close-up","secondary")}</div>`);
  $("reading").onchange=e=>{reading=e.target.value;stop();difference(photo)};
  bindSample();
  let lastDrawn=-1;
  const seek=timeline("Step",N,start||N,n=>{
    if(lastDrawn===n)return;
    const sources=photo?[PORTRAITS[subject]]:[get("baseline").images[k],get(reading).images[k]];
    lastDrawn=sources.every(src=>loadImage(src).naturalWidth)?n:-1;
    const c=counts[n-1];
    $("differenceCount").innerHTML=`<b>${c}</b> of ${edges[n]} ${edges[n]===1?"token":"tokens"} ${c===1?"differs":"differ"}`;
    all("[data-drift]").forEach((b,i)=>{b.className=i+1===n?"here":i+1<n?"":"future"});
    const marks=delta.changed.filter(p=>layout.when[p]<=n);
    if(photo){
      if(!$("tokenMap"))$("changes").innerHTML=`<div class="picture" style="width:min(100%,55cqh)">${board("tokenMap",label+" photo with changed tokens in red")}</div>`;
      drawGrid("tokenMap",sources[0],layout,n,{marks});
    }else{
      const p=marks[0];
      $("changes").innerHTML=`<div class="twoPhotos">${["baseline",reading].map((id,i)=>`<div>${board("img"+i,methods[id][0])}${methods[id][0]}</div>`).join("")}</div>
      ${p!=null?'<div class="zooms"><canvas id="zoomA" width="300" height="300"></canvas><span>First changed<br>location</span><canvas id="zoomB" width="300" height="300"></canvas></div>':""}`;
      [get("baseline"),get(reading)].forEach((row,i)=>{
        drawGrid("img"+i,row.images[k],layout,n,{marks:i?marks:[],focus:p??-1});
        if(p!=null)magnify(i?"zoomB":"zoomA",row.images[k],p);
      });
    }
    $("changeNote").innerHTML=result(!start?"Every token matched.":n<start?"All tokens so far match.":n===start?"The first disagreement.":n===N?`${c} of 256 token positions differ.`:`${edges[n]-c} positions still match.`,
      n===N&&start&&start<N?`The first change at step ${start} altered the context for later predictions.`:n===N?equality(get(reading),k,data):n===start?'Red marks the first changed patch.' :"A token represents one patch. It can affect pixels beyond that patch.");
  },{rate:220});
  if($("pictureMode"))bindSegment("pictureMode",mode=>{
    photo=mode==="photo";
    document.querySelector(".lede p").textContent=explanation();
    lastDrawn=-1;
    currentDraw();
  });
  all("[data-drift]").forEach(b=>b.onclick=()=>seek(+b.dataset.drift));
  $("first").onclick=()=>seek(start||N);$("end").onclick=()=>seek(N);
  if(chapter>=0)chapterFrame=seconds=>{
    const first=Math.max(1,(start||N)-6);
    const step=Math.round(playbackValue(first,N,7800,seconds*1000));
    if(lastDrawn!==step)seek(step);
  };
  if(goAuto&&start&&!reduced.matches){seek(Math.max(1,start-6));$("play").click()}
}

function pairSourceView(mapText,outputText){
  let photo=illustrated();
  function description(){return photo?mapText:outputText}
  function controls(next){
    return photo?`<div class="row">${segment("pairSource",[["photo","Photo map"],["output","See generated image"]],"photo","Image source")}${next}</div>`:next;
  }
  function display(){
    $("pairB").parentElement.hidden=$("zoomB").hidden=photo;
    $("pairA").parentElement.style.width=photo?"min(80%,43cqh)":"";
    $("zoomA").style.maxWidth=photo?"90%":"";
    const title=photo?"Photo map":"Baseline";
    text("firstName",title);
    $("pairA").setAttribute("aria-label",title+", select a patch");
    $("zoomA").setAttribute("aria-label",title+" close-up");
    document.querySelector(".lede p").textContent=description();
  }
  function bind(){
    display();
    if($("pairSource"))bindSegment("pairSource",mode=>{
      photo=mode==="photo";
      display();
      currentDraw();
    });
  }
  return {description,controls,bind,get photo(){return photo}};
}

function pairs(){
  const choices=record.rows.filter(row=>row.id!=="baseline");
  if(!choices.some(row=>row.id===reading))reading=choices.at(-1).id;
  const layout=schedule(record.groups,record.order);
  const source=ref(),k=sampleIndex;
  const view=pairSourceView(
    "This photo illustrates the patch positions. Red squares mark tokens that differed from the baseline in the recorded run. Select a patch to magnify it.",
    "These are the GPU outputs. Select a patch to magnify it in both images. Red squares mark changed tokens. The decoder blends neighboring tokens, so changes can affect pixels beyond each square.");
  screen(`${esc(runSubject(record))} · Inspect a patch`,view.description(),
    runLabel(),comparisonView(`<div class="row">${options("reader","Compare with baseline",choices.map(({id})=>[id,methods[id][0]]),reading)}${samplePicker()}</div>`),
    view.controls(link("difference","First change","secondary")));
  view.bind();
  bindSample();
  function select(id){
    reading=id;
    const row=rowFor(id),comparison=compareIDs(source.tokens[k],row.tokens[k],layout);
    const first=earliest(comparison.counts);
    inspectPair(view,source.images[k],row.images[k],methods[id][0],comparison.changed,first,
      result(`${two(source.total)} ms vs. ${two(row.total)} ms.`,equality(row,k)));
  }
  $("reader").onchange=e=>select(e.target.value);
  select(reading);
}

const splitReaders=["Baseline","Fixed tiles","Tuned tiles","Two kernels"];
function retriever(){
  const details=[
    "",
    "Split attention uses one kernel and the same tile size for every group.",
    "Split attention tests tile sizes and picks one for each group shape.",
    "Separate kernels process earlier patches and new positions. A final operation combines their results."
  ];
  const view=pairSourceView(
    "The selected photo illustrates patch positions. Red squares show token changes from a separate golden retriever experiment. Switch to the generated images to see that test.",
    "These GPU outputs come from the golden retriever experiment. A tile is a block of rows the GPU processes together. Red squares show which tokens differ from the baseline.");
  screen("Split attention · Three ways to read the cache",view.description(),
    "L40S · Golden retriever · 20 steps · Median of five timing blocks",
    comparisonView(segment("reader",splitReaders.slice(1).map((s,i)=>[i+1,s]),1,"Split attention variant")),
    view.controls(link("pairs","Close-up","secondary")));
  view.bind();
  function select(id){
    const row=STUDY.samples[id],a=STUDY.samples[0];
    inspectPair(view,photos.dog0,photos["dog"+id],splitReaders[id],row.changed,row.first,
      result(`${a.clock.at(-1)} ms vs. ${row.clock.at(-1)} ms.`,details[id]));
  }
  bindSegment("reader",v=>select(+v));
  select(1);
}

function comparisonView(controls){
  return `<div class="pairsbox">
    <div class="bar">${controls}<label><input id="showMarks" type="checkbox" checked> Mark changes</label></div>
    <div class="pairvisual">
      <div class="paired">${board("pairA","Baseline, select a patch",true)}<b id="firstName">Baseline</b></div>
      <div class="paired">${board("pairB","Alternative, select a patch",true)}<b id="otherName"></b></div>
      <div class="magnified">
        <div class="zooms"><canvas id="zoomA" width="300" height="300" aria-label="Baseline close-up"></canvas><canvas id="zoomB" width="300" height="300" aria-label="Alternative close-up"></canvas></div>
        <div id="pairStats" aria-live="polite"></div>
      </div>
    </div>
    <div class="transport patchPicker">${btn("previousPatch","Previous","secondary")}${slider("patchChoice",1,256,1,"Inspect a patch")}<b id="patchIndex"></b>${btn("nextPatch","Next change","solid")}</div>
    <div id="outcome"></div>
  </div>`;
}
function inspectPair(view,a,b,name,changed,first,summary){
  const sequence=changed.length?changed:range(256);
  let picked=sequence[0];
  text("otherName",name);
  $("pairB").setAttribute("aria-label",name+", select a patch");
  $("outcome").innerHTML=summary;
  $("patchChoice").setAttribute("aria-label",changed.length?"Browse changed tokens":"Browse matching tokens");
  text("previousPatch",changed.length?"Prev. change":"Prev. patch");
  text("nextPatch",changed.length?"Next change":"Next patch");
  const draw=()=>{
    const marks=$("showMarks").checked?changed:[];
    if(view.photo){
      drawGrid("pairA",PORTRAITS[subject],plan,plan.n,{focus:picked,marks});
      magnify("zoomA",PORTRAITS[subject],picked);
    }else{
      drawGrid("pairA",a,plan,plan.n,{focus:picked});
      drawGrid("pairB",b,plan,plan.n,{focus:picked,marks});
      magnify("zoomA",a,picked);magnify("zoomB",b,picked);
    }
    const index=sequence.indexOf(picked);
    const status=changed.includes(picked)?"differs":"matches";
    const position=`Row ${1+(picked>>4)}, column ${1+picked%16}`;
    $("pairStats").innerHTML=`<strong>${changed.length} of 256 tokens differ</strong>
      <p>${first?"First change at step "+first+".":"All token IDs match."}<br>${position} · ${status}</p>`;
    text("patchIndex",index<0?"Match":`${index+1} / ${sequence.length}`);
    const sliderEl=$("patchChoice");
    sliderEl.max=Math.max(2,sequence.length);
    sliderEl.disabled=sequence.length<2;
    slide("patchChoice",Math.max(1,index+1),position+", "+status);
    for(const id of ["previousPatch","nextPatch"])$(id).disabled=sequence.length===1&&index===0;
  };
  function choose(p){picked=p;draw()}
  function move(delta){
    const i=sequence.indexOf(picked);
    choose(sequence[i<0?(delta>0?0:sequence.length-1):(i+delta+sequence.length)%sequence.length]);
  }
  for(const id of ["pairA","pairB"])pickCell($(id),()=>picked,choose);
  $("showMarks").onchange=draw;
  $("nextPatch").onclick=()=>move(1);
  $("previousPatch").onclick=()=>move(-1);
  watch("patchChoice",n=>choose(sequence[n-1]));
  currentDraw=draw;
  draw();
}
