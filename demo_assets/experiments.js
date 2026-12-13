"use strict";

function cache() {
  const fromRun=liveData();
  const layout=fromRun?schedule(record.groups,record.order):plan;
  const image=fromRun?ref().images[sampleIndex]:photos[subject];
  let slot=fromRun?layout.offsets[Math.floor(layout.n*0.65)]+1:149;
  const first=layout.when[layout.order[slot-1]];
  screen("Far apart in the image, side by side in memory",
    "Each patch gets a number called a token. A cache holds information about earlier tokens. Click a patch to find its address and see when the model can use it.",
    fromRun?runLabel():"LPD · 16 × 16 patches · 20-step order · H20 write comparison",`
    <div class="split memoryview">
      <div class="picture">${board("space","Choose any patch with the pointer or arrow keys",true)}</div>
      <div class="explain">
        <div class="bar"><h3 id="slotLabel"></h3>${btn("follow","Follow patch","quiet")}</div>
        <div class="slots" id="slots" aria-label="Cache rows in generation order">${range(256).map(i=>`<i title="Slot ${i+1}" data-slot="${i+1}"></i>`).join("")}</div>
        ${key([["past","Stored"],["added","New context"],["active","Marker"],["target","Selected"]])}
        <div class="codepair"><span>Index list</span><code id="list"></code><span>One range</span><code id="slice"></code></div>
        <div id="slotInfo"></div>
      </div>
    </div>`+player(layout.n),btn("why","What is stored?","secondary"));
  $("why").onclick=()=>pop("What does the cache remember?",`<p>At each layer, attention looks for earlier patches relevant to a new prediction. A <strong>key</strong> describes what to match. A <strong>value</strong> carries the information that attention retrieves. The model keeps both in a key–value cache.</p>
  <p>Slot 0 holds the image class. The next 256 slots follow prediction order. Each step writes the previous group as context and the next group as temporary position markers. The blue markers carry location information. Their sampled content arrives at the next step.</p>
  <p>The rows for both groups are consecutive. Giving the GPU one range per array saved 16.5% over listing the same rows in the H20 cache experiment. The shape and timing of the writes change. The positions that attention can read stay the same.</p>`);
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
    const indices=range(end-start).map(i=>start+i);
    text("list","["+ (indices.length>5?`${start}, ${start+1}, …, ${end-1}`:indices.join(", "))+"]");
    text("slice",`cache[${start}:${end}] · ${end-start} rows`);
    const fate=when===layout.n?"The final group needs no later write.":`From step ${when+1} onward, the model can use this patch.`;
    const detail=n<when?`Its marker arrives in step ${when}.`:n===when?when===layout.n?fate:`At step ${n+1}, the model stores its content in place of the marker.`:fate;
    $("slotInfo").innerHTML=result(n<when?"This patch is still ahead.":n===when?"The model predicts this patch now.":`Step ${when} predicted this patch.`,detail);
    text("follow",last===when&&when<layout.n?"See next step":"Find prediction");
  });
  function choose(p){slot=layout.rank[p];seek(layout.when[p])}
  pickCell($("space"),()=>layout.order[slot-1],choose);
  $("slots").onclick=e=>{if(e.target.dataset.slot)choose(layout.order[+e.target.dataset.slot-1])};
  $("follow").onclick=()=>{const n=layout.when[layout.order[slot-1]];seek(last===n?Math.min(layout.n,n+1):n)};
}
function activity() {
  const modes=STUDY.execs;
  screen("What happens between GPU operations?",
    "The CPU launches thousands of small GPU programs. Preparing the buffers saves work. Recording each step lets the GPU replay it without waiting for the CPU between operations.",
    "NVIDIA H20 · 20 steps · One image per request · Decoder included",`
    <div class="tracebox">
      <div class="bar">${key([["active","GPU busy"],["empty","Idle"]])}${segment("zoom",[["full","Full request"],["detail","First 5 ms"]],"full","Trace window")}</div>
      <div class="traces">
        ${modes.map((m,i)=>`<article><div class="tracehead"><h3>${m.name}</h3><span>${pct(m.util/100)} busy</span><b>${number(m.gaps)} gaps</b></div><canvas id="trace${i}" width="2100" height="80" role="img" aria-label="${m.name} GPU activity"></canvas></article>`).join("")}
        <div id="axis"></div>
      </div>
      <div class="bar after">${btn("play",ico("play")+"Trace","solid")}<small>Blue intensity shows time busy. Gaps exceed 10 µs.</small></div>
      <div class="ribbon">${modes.map(m=>stat(two(m.ms)+" ms",m.name)).join("")}${stat("3.81×","warm speedup","accent")}</div>
      ${result("GPU activity rose from 17% to 86%.","We recorded the traces separately so the profiler would not affect the times shown here.")}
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
}

function payback() {
  screen("When does replay pay for itself?",
    "Recording the GPU operations costs time once. Change the number of images you request one after another. Each request generates one image.",
    "H20 · Setup plus median warm latency × requests · Weights already loaded",`
    <div class="calculator">
      <div class="bar"><label>Requests <input type="number" id="requestCount" value="4" min="1" max="10000"></label>
        <div class="row presets">${[1,4,6,8,1000].map(n=>btn("n"+n,number(n),"secondary")).join("")}</div></div>
      ${slider("requests",0,1000,0,"Successive single-image requests")}
      ${key([["warmup","One-time setup"],["active","Time generating images"]])}
      <div id="costs" class="costs"></div>
      <div id="decision"></div>
    </div>`);
  function update(n){
    n=clamp(Math.round(n)||1,1,10000);$("requestCount").value=n;
    slide("requests",n<=20?(n-1)*20:380+620*Math.log(n/20)/Math.log(500),n+" requests");
    const modes=profile(n), min=Math.min(...modes.map(m=>m.total)),max=Math.max(...modes.map(m=>m.total));
    const winner=modes.find(x=>x.total===min);
    $("costs").innerHTML=modes.map(m=>`<div class="cost ${m===winner?"best":""}"><div class="bar"><h3>${m.name}${m===winner?" · Fastest":""}</h3><b>${ms(m.total)}</b></div>
      <div class="stackbar"><i style="width:${100*m.setup/max}%"></i><i style="width:${100*n*m.ms/max}%"></i></div>
      <small>${number(m.setup)} ms setup + ${number(n)} × ${two(m.ms)} ms</small></div>`).join("");
    const win=modes[0].total-min;
    $("decision").innerHTML=result(winner.name+" is fastest.", win>0?`Save ${ms(win)} over eager execution. Replay beats eager at 4 requests and preparation alone at 6.`:
      `Replay still costs ${ms(modes[2].total-min)} extra. Its setup takes ${ms(modes[2].setup)}.`);
    all(".presets button").forEach(b=>b.setAttribute("aria-pressed",String(b.id==="n"+n)));
  }
  watch("requests",v=>update(v<=380?1+v/20:20*500**((v-380)/620)));
  $("requestCount").onchange=e=>update(+e.target.value);
  all(".presets button").forEach(b=>b.onclick=()=>update(+b.id.slice(1)));
  update(4);
}

let useLast=false;
const selectedRun=()=>useLast&&record?record:recordings.get(258);
function difference(){
  const data=selectedRun(),k=data===record?sampleIndex:0;
  const layout=schedule(data.groups,data.order);
  const choices=data.rows.map(r=>r.id).filter(x=>x!=="baseline");
  if(!choices.includes(reading))reading=choices.at(-1);
  const get=id=>data.rows.find(r=>r.id===id);
  const delta=compareIDs(get("baseline").tokens[k],get(reading).tokens[k],layout);
  const counts=delta.counts, edges=layout.offsets;
  const start=earliest(counts), N=counts.length;
  screen("How far can one changed token spread?",
    "Each token describes a patch. A tiny rounding difference can change which token the model picks. Later predictions can then change because they use that patch.",
    runLabel(data),`
    <div class="drift">
      <div class="bar"><div class="row">${options("reading","Compare with baseline",choices.map(id=>[id,methods[id][0]]),reading)}${data===record?samplePicker():""}</div>
        ${btn("first",start?"First change · "+start:"All match","secondary")}${btn("end","Final step","quiet")}</div>
      <div class="driftbody">
        <div class="driftdata">
          <div class="bignum" id="differenceCount"></div>
          <div class="columns">${range(N).map(i=>`<button data-drift="${i+1}" aria-label="Step ${i+1}, ${counts[i]} of ${edges[i+1]} differ">
           <i style="height:${100*(edges[i+1]-counts[i])/256}%"></i><i style="height:${100*counts[i]/256}%"></i></button>`).join("")}</div>
          <div class="bar axis"><span>Step 1</span><span>Step ${N}</span></div>
          ${key([["past","Matching tokens"],["diff","Changed tokens"]])}
        </div>
        <div id="changes" class="changes"></div>
      </div>
      ${player(N)}
      <div id="changeNote"></div>
    </div>`,record&&record!==recordings.get(258)?btn("switchCase",useLast?"Samoyed example":"Last run","secondary"):link("pairs","Inspect a photo pair","secondary"));
  if($("switchCase"))$("switchCase").onclick=()=>{useLast=!useLast;reading="fused_reader";go("difference")};
  $("reading").onchange=e=>{reading=e.target.value;go("difference")};
  bindSample();
  let lastDrawn=-1;
  const seek=timeline("Step",N,start||N,n=>{
    if(lastDrawn===n)return;
    lastDrawn=[get("baseline"),get(reading)].every(r=>loadImage(r.images[k]).naturalWidth)?n:-1;
    const c=counts[n-1];
    $("differenceCount").innerHTML=`<b>${c}</b> of ${edges[n]} ${edges[n]===1?"token":"tokens"} ${c===1?"differs":"differ"}`;
    all("[data-drift]").forEach((b,i)=>{b.className=i+1===n?"here":i+1<n?"":"future"});
    {
      const marks=delta.changed.filter(p=>layout.when[p]<=n);
      const p=marks[0];
      $("changes").innerHTML=`<div class="twoPhotos">${["baseline",reading].map((id,i)=>`<div>${board("img"+i,methods[id][0])}${methods[id][0]}</div>`).join("")}</div>
      ${p!=null?'<div class="zooms"><canvas id="zoomA" width="300" height="300"></canvas><span>First changed<br>location</span><canvas id="zoomB" width="300" height="300"></canvas></div>':""}`;
      [get("baseline"),get(reading)].forEach((row,i)=>{
        drawGrid("img"+i,row.images[k],layout,n,{marks:i?marks:[],focus:p??-1});
        if(p!=null)magnify(i?"zoomB":"zoomA",row.images[k],p);
      });
    }
    $("changeNote").innerHTML=result(!start?"Every token matched.":n<start?"Still identical.":n===start?"The first disagreement.":n===N?"Final image.":`${edges[n]-c} positions still match.`,
      n===N?equality(get(reading),k,data):n===start?"Resume playback to see how later predictions change.":"A token represents one patch. It can affect pixels beyond that patch.");
  },{pause:start,rate:184});
  all("[data-drift]").forEach(b=>b.onclick=()=>seek(+b.dataset.drift));
  $("first").onclick=()=>seek(start||N);$("end").onclick=()=>seek(N);
  if(goAuto&&start&&!reduced.matches){seek(Math.max(1,start-6));$("play").click()}
}

function pairs(){
  let i=1, picked=STUDY.samples[1].changed[0], show=true;
  screen("Where do two images differ?",
    "These images came from the same class and seed. Red squares mark different token IDs. Select a patch to magnify the same location in both final images.",
    "L40S · Golden retriever · 20 steps · Seed 0 · One image · Median of 5 timing blocks",`
    <div class="pairsbox">
      <div class="bar">${segment("reader",STUDY.samples.slice(1).map((x,j)=>[j+1,x.name]),i,"Attention reader")}
       <label><input id="showMarks" type="checkbox" checked> Mark changes</label></div>
      <div class="pairvisual">
        <div class="paired">${board("dogA","PyTorch sample",true)}<b>PyTorch</b></div>
        <div class="paired">${board("dogB","Alternate kernel sample",true)}<b id="dogName"></b></div>
        <div class="magnified"><div class="zooms"><canvas id="zoomA" width="300" height="300"></canvas><canvas id="zoomB" width="300" height="300"></canvas></div><div id="pairStats"></div></div>
      </div>
      <div class="transport">${btn("play",ico("play")+"Race","solid")}${slider("dogClock",0,173,173,"Recorded time in milliseconds")}<b id="clockLabel"></b></div>
      <div id="outcome"></div>
    </div>`);
  let t=0;
  function draw(v){
    const a=STUDY.samples[0], b=STUDY.samples[i],end=b.clock.at(-1);
    t=Math.min(v,end);
    slide("dogClock",t);
    text("clockLabel",number(t)+" ms");
    const drawOne=(id,j,x)=>{
      drawGrid(id,photos["dog"+j],plan,20,{marks:show&&j?b.changed:[],focus:picked});
      magnify(j?"zoomB":"zoomA",photos["dog"+j],picked);
      const elapsed=stepsDone(x.clock,t);
      return elapsed===21?"Ready":elapsed===20?"Decoding":`Step ${elapsed} / 20`;
    };
    const left=drawOne("dogA",0,a),right=drawOne("dogB",i,b);
    $("dogA").nextElementSibling.textContent="PyTorch · "+left;text("dogName",b.name+" · "+right);
    $("pairStats").innerHTML=`<strong>${b.changed.length} of 256 differ</strong><p>First change at step ${b.first}. The selected token ${b.changed.includes(picked)?"differs":"matches"}.</p>`;
    $("outcome").innerHTML=result("PyTorch finished in 158 ms.",`${b.name} took ${end} ms. The counters replay recorded steps. Both photos show the final decoded images.`);
  }
  function choose(p){picked=p;draw(t)}
  for(const id of ["dogA","dogB"])pickCell($(id),()=>picked,choose);
  $("showMarks").onchange=e=>{show=e.target.checked;draw(t)};
  function select(v){stop();i=+v;picked=STUDY.samples[i].changed[0];$("dogClock").max=STUDY.samples[i].clock.at(-1);draw(999)}
  bindSegment("reader",select);
  watch("dogClock",v=>{stop();draw(v)});
  $("play").onclick=()=>{
    if(anim){stop();return}
    const end=STUDY.samples[i].clock.at(-1);
    if(t>=end)t=0;
    const until=t<158?158:end;
    play(t,until,(until-t)*28,draw,()=>{$("play").innerHTML=t===158?ico("play")+"Continue":ico("again")+"Race"},$("play"));
  };
  currentDraw=()=>draw(t);select(1);
}
