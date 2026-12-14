"use strict";

let compareID=null, methodIndex=4, reading="fused_reader";
const gpuLabel=data=>esc(data.gpu.replace("NVIDIA ","").replace(" Workstation Edition",""));
const runSubject=data=>recordings.get(data.cid)===data?names[data.cid]:classLabel(data.cid);
const runLabel=(data=record)=>`${data!==record||sourceMode==="recorded"?"Recorded":sourceMode==="import"?"Saved":"Live"} · ${gpuLabel(data)} · ${esc(runSubject(data))} · Batch ${data.batch}${data.batch>1?" · Image "+(sampleIndex+1):""} · ${data.groups.length} steps`;
let showingStudy=false;
const liveData=()=>!showingStudy && !!record;
function showStudy(){go("study",true)}
const rowFor=id=>record?.rows.find(x=>x.id===id);
const ref=()=>rowFor("baseline");
// Hashes refer to the original pixels even when the server sends a JPEG preview.
function rgbComparison(rows,k) {
  const hashes=rows.map(r=>r.hashes?.[k]);
  if(new Set(hashes.filter(Boolean)).size>1)return "RGB pixels differ";
  return hashes.every(Boolean)?"RGB pixels match":"RGB unchecked";
}
function equality(row,k,data=record) {
  const a=data.rows.find(r=>r.id==="baseline");
  if(!a)return "";
  const delta=compareIDs(a.tokens[k],row.tokens[k],schedule(data.groups,data.order));
  const token=delta?`${256-delta.changed.length}/256 token positions match`:"Token comparison unavailable";
  return token+" · "+rgbComparison([a,row],k);
}
const samplePicker=()=>liveData()&&record.batch>1?
  options("sample","Image in batch",range(record.batch).map(i=>[i,`Image ${i+1} / ${record.batch}`]),sampleIndex):"";
function bindSample(){
  if($("sample"))$("sample").onchange=e=>{
    const keepGrid=page==="nine" && !$("film").hidden;
    artwork.clear();
    sampleIndex=Number(e.target.value);
    go(page);
    if(keepGrid)$("viewNine").click();
  };
}
function chooseCompare(id) {compareID=id;go("race",true)}
function race(){
  const actual=liveData(), k=sampleIndex, outputs=showOutput();
  const layout=actual?schedule(record.groups,record.order):plan;
  const scheduled=actual && record.boundary==="after_sample";
  const pair=actual&&compareID&&rowFor(compareID);
  const records=actual?(pair?[ref(),pair]:overviewIDs.map(rowFor).filter(Boolean)):null;
  const rows=actual ? (records.length>1?records:record.rows.slice(0,3)).map(r=>({...r,name:methods[r.id][0],
    desc:r.id==="baseline"?"List each address separately":r.id==="ml_patch"?"Plan and combine the writes":r.id==="ranged_writes"?"Write one range per group":methodCue[r.id]})) :
    STUDY.write.map((x,i)=>({name:["Released LPD","Reused cache","Range writes"][i],
      desc:["New cache · index list","Same storage · index list","One range per group"][i],
      total:x.total,marks:layout.groups.map((_,j)=>x.sample*(j+1)/layout.n)}));
  const goal=Math.min(...rows.map(r=>r.total)), end=Math.max(...rows.map(r=>r.total)), leader=rows.find(r=>r.total===goal);
  const b=rows[0], delta=actual?rows.slice(1).map(x=>compareIDs(b.tokens[k],x.tokens[k],layout)):null;
  const stable=actual&&delta.every(x=>x&&!x.changed.length);
  const message=outputs?
    "Each lane reveals its final image in prediction order. Compare GPU times or choose Same step to see which token IDs differ.":chapter>=0?
    "LPD predicts 256 patches in groups. We changed how the GPU stores each group for later steps. The photo shows the order of prediction.":actual?
    (scheduled?"The photo reveals patches as the GPU predicts them. Compare progress at the same time or token IDs at the same step.":"The photo shows confirmed patches. Counts give the possible range between measurements. Choose Same step to compare token IDs."):
    "First reuse memory and prepare the attention masks. Then replace each list of addresses with a range. The image illustrates progress between measured times.";
  const more=!actual?"":record.rows.length===9?link("nine","Race all nine","solid"):
    backend?btn("raceMore","Run all nine","solid"):link("nine","Compare methods","solid");
  screen(actual?"How quickly can the GPU draw "+(record.batch===1?"one image?":"a batch of "+record.batch+"?"):"Can better memory use shorten the wait?",message,
    actual?runLabel():"H20 · One image · 20 steps · Median of 7 blocks",`
    <div class="racebox">
      <div class="bar">
        ${segment("alignment",[["time","Same time"],["step","Same step"]],"time","Playback alignment")}
        <small class="photoLabel">${outputs?esc(runSubject(record))+" · ":""}${imageLabel()}</small>
        ${actual?`<div class="row">${samplePicker()}${btn("saveRace",ico("save")+"Save","quiet",'aria-label="Save GPU run as JSON"')}</div>`:""}
      </div>
      <div id="lanes" class="lanes ${rows.length===2?"two":""}">
        ${rows.map((r,i)=>`<article id="lane${i}"><h3>${r.name}</h3><span>${r.desc}</span>
          <div class="capture">${board("c"+i,r.name+" · "+imageLabel())}<div class="stamp">${ico("check")} Ready</div></div>
          <div class="metrics"><b>${two(r.total)} ms</b><strong>${(b.total/r.total).toFixed(2)}×</strong></div>
          <div class="runbar"><i id="progress${i}"></i></div><small id="detail${i}"></small></article>`).join("")}
      </div>
      ${rows.length===3?`<div class="phoneOnly">${segment("pairView",[[1,rows[1].name],[2,rows[2].name]],2,"Compare baseline with")}</div>`:""}
      <div class="transport">${btn("play",ico("play")+"Play","solid")}${slider("clock",0,end,0,"Elapsed GPU time",0.001)}<b id="clockLabel"></b>${btn("finish","Finish","secondary")}</div>
      <div class="outcome" id="outcome" aria-live="polite"></div>
    </div>`,
    `<div class="row">${more}${btn("study",actual?"H20 study":"Back to race","secondary")}${actual?btn("change",sourceMode==="recorded"?"Change subject":ico("tune")+"Settings","secondary"):""}</div>`);
  let time=0, byStep=false, target=2, lastMessage="";
  function selectPair(v){
    target=+v;
    if(rows.length===3){
      $("lanes").classList.toggle("middle",target===1);
      all("#pairView button").forEach(el=>el.setAttribute("aria-pressed",String(+el.dataset.opt===target)));
    }
  }
  if($("pairView")){
    bindSegment("pairView",selectPair);
    swipe($("lanes"),()=>selectPair(target===1?2:1));
  }
  function update(t){
    time=byStep?Math.round(t):t;
    const clock=byStep?`Step ${time} / ${layout.n}`:`${time.toFixed(1)} ms`;
    slide("clock",time,clock);text("clockLabel",clock);
    let baseLeft="";
    rows.forEach((r,i)=>{
      const done=byStep?time===layout.n:time>=r.total-1e-6;
      const [step,high]=byStep?[time,time]:progressAt(r,layout,time,actual?record.boundary:"estimate");
      const count=layout.offsets[step], upper=layout.offsets[high];
      const amount=count===upper?count:count+"–"+upper;
      if(i===0&&count<256&&actual)baseLeft=count===upper?String(256-count):`${256-upper}–${256-count}`;
      const marks=byStep&&actual&&i>0?delta[i-1].changed.filter(p=>layout.when[p]<=step):[];
      drawGrid("c"+i,runImage(r),layout,step,{marks});
      $("lane"+i).classList.toggle("ready",done);
      $("progress"+i).style.width=(100*(byStep?time/layout.n:Math.min(1,time/r.total)))+"%";
      text("detail"+i,byStep&&actual&&i?`${marks.length} of ${count} differ`:done?"GPU finished":
        step===layout.n?"Decoding pixels":(actual||byStep?"":"≈ ")+amount+" / 256 patches");
    });
    const complete=byStep?time===layout.n:time>=end-1e-5;
    let msg;
    if(byStep&&actual)msg=result(stable?"All 256 GPU token IDs match.":"Red outlines mark differences in GPU token IDs.",
      complete?rgbComparison(rows,k)+".":"Each patch corresponds to one token position.");
    else if(byStep)msg=result("All three methods use the same positions.", "A separate test checked tokens and pixels.");
    else if(complete){
      const saving=b.total-goal;
      const outcome=actual?(rows.length===2?equality(rows[1],k):(stable?"All 256 token IDs match":"Token IDs differ")+" · "+rgbComparison(rows,k)):
        "Changing just the write saved 16.5%. All 16 paired images matched pixel for pixel in a separate test.";
      msg=result(saving>0?`${leader.name} saved ${saving.toFixed(1)} ms.`:"The baseline finished first.",actual?"GPU results · "+outcome:outcome);
    }else if(time>=goal-1e-5){
      const left=Math.max(0,b.total-time);
      const remaining=left>0?(baseLeft?`${baseLeft} patches and ${left.toFixed(1)} ms left for the baseline.`:`${left.toFixed(1)} ms left for the baseline.`):"The other runs are still finishing.";
      msg=result(leader.name+" finished first.",remaining);
    }else msg=result(rows.length===2?"One clock, two methods.":"One clock, three methods.",
      outputs?"Each lane replays its own GPU timings and output.":actual?"GPU timings set the pace. The same photo shows each method’s progress.":"The recorded totals set the pace. The patches illustrate the prediction order.");
    if(lastMessage!==msg){$("outcome").innerHTML=msg;lastMessage=msg}
  }
  function toggle(){
    if(anim){stop();return}
    const limit=byStep?layout.n:end;
    if(time>=limit-1e-5)time=0;
    play(time,limit,Math.max(320,(limit-time)/limit*5350),update,()=>{
      $("play").innerHTML=ico("again")+"Replay";
    },$("play"));
  }
  $("play").onclick=toggle;
  $("finish").onclick=()=>{stop();update(byStep?layout.n:end);$("play").innerHTML=ico("again")+"Replay"};
  bindSegment("alignment",v=>{
    const step=byStep?time:progressAt(b,layout,time,actual?record.boundary:"estimate")[0];
    const next=v==="step";
    if(next===byStep)return;
    stop();
    const val=next?step:time===layout.n?end:time?b.marks[time-(actual&&!scheduled?0:1)]:0;
    byStep=next;$("clock").max=next?layout.n:end;$("clock").step=next?1:0.001;
    $("clock").setAttribute("aria-label",next?"Generation step":"Elapsed milliseconds");
    update(val);$("play").innerHTML=ico("play")+"Play";
  });
  watch("clock",v=>{stop();update(v);$("play").innerHTML=ico("play")+"Play"});
  if($("saveRace"))$("saveRace").onclick=exportRun;
  $("study").onclick=actual?showStudy:()=>go("race",true);
  if($("raceMore"))$("raceMore").onclick=extendRun;
  if($("change"))$("change").onclick=sourceMode==="import"?sourceDialog:sourceMode==="recorded"?gallery:()=>openSettings(false);
  bindSample();currentDraw=()=>update(time);
  if(chapter>=0)chapterFrame=seconds=>{
    const value=playbackValue(0,end,6800,seconds*1000);
    if(byStep){$("alignment").querySelector('[data-opt="time"]').click()}
    if(value!==time)update(value);
  };
  update(goAuto&&!reduced.matches?0:end);
  if(goAuto&&!reduced.matches)toggle();
}
// Keep the explanation next to its time in both views of the race.
const methodCue={
  baseline:"List each memory address",
  ranged_writes:"Write a range of rows",
  hh_layout:"Keep the same layout",
  hn_layout:"Copy into a new layout",
  ml_patch:"Plan and combine writes",
  final_query_only:"Skip unused predictions",
  split_unified_fixed:"Skip blocked patch pairs",
  direct_reader:"Read rows in place",
  fused_reader:"Build rows as needed"
};
function nine() {
  const data=record,k=sampleIndex,outputs=showOutput();
  const layout=schedule(data.groups,data.order);
  // A three-way run has no measurements for the other six methods.
  const items=data.rows.map(row=>({id:row.id,ms:row.total,row,
    hint:row.fallback?"Library fallback":methodCue[row.id]}));
  const complete=items.length===ids.length;
  const gridName=outputs?"Output grid":"Photo grid";
  const refTime=items[0].ms,max=Math.max(...items.map(x=>x.ms));
  const fastest=items.reduce((a,b)=>a.ms<b.ms?a:b);
  const describe=grid=>(complete?
    "The first five methods change how the GPU stores predictions. The last four change how it uses them. ":
    `This run timed ${items.length} methods. `)+
    (grid?outputs?"Each tile replays that method’s output.":"The same photo shows each method’s progress.":"Shorter bars mean less time.");
  const title=outputs?`${esc(runSubject(data))} · ${items.length} methods`:
    complete?"Nine ways to run the same model":"Methods in this run";
  screen(title,describe(false),
    imageLabel()+" · "+runLabel(),
    `<div class="ninebox" id="numbers"><div class="ranking" style="grid-template-rows:repeat(${items.length+1},1fr)"><div class="tableline tablehead"><span>Method and change</span><span>${data.batch>1?"Batch time":"Time to image"}</span><span>Speedup</span></div>
    ${items.map((r,i)=>`<button data-method="${i}" class="tableline ${r===fastest?"champ":""}" data-family="${ids.indexOf(r.id)<5?"write":"read"}">
      <span>${methods[r.id][0]}<small class="rowCue">${r.hint}</small></span><span class="hbar"><i id="moving${i}" style="width:${r.ms/max*100}%"></i><b>${r.ms.toFixed(1)} ms</b></span><span>${(refTime/r.ms).toFixed(2)}×</span></button>`).join("")}
    </div><div class="methodPanel" id="methodPanel"></div></div>
    <div class="film${items.length<=3?" shortGrid":""}" id="film" style="--rows:${Math.ceil(items.length/3)}" hidden>${items.map(({id,ms,hint},i)=>`<button data-watch="${i}" data-family="${ids.indexOf(id)<5?"write":"read"}">
      ${board("film"+i,methods[id][0]+" · "+imageLabel())}<span><strong>${methods[id][0]}</strong><span class="filmCue">${hint}</span><b>${ms.toFixed(1)} ms</b><small id="state${i}"></small></span></button>`).join("")}</div>
    <div class="transport">${btn("play",ico("play")+"Race","solid")}${slider("clock",0,max,max,"Elapsed GPU time","any")}<b id="clockLabel"></b></div>`,
    `<div class="row">${samplePicker()}${btn("viewNine",gridName,"secondary")}${btn("runAll",backend?ico("chip")+"Run all nine":ico("grid")+"Subjects","secondary")}</div>`);
  $("runAll").onclick=backend?extendRun:gallery;
  bindSample();
  function show(i) {
    methodIndex=ids.indexOf(items[i].id);
    const {id,ms,row:other}=items[i], info=methods[id];
    const match=256-compareIDs(items[0].row.tokens[k],other.tokens[k],layout).changed.length;
    all("[data-method]").forEach((b,j)=>b.setAttribute("aria-pressed",String(i===j)));
    $("methodPanel").innerHTML=`<div><h2>${info[0]}</h2>
      <p>${other?.fallback?"Fallback to library attention on this server. ":""}${info[1]}</p></div>
      <div class="methodStat"><img alt="${info[0]} · ${imageLabel()}">
      ${stat((refTime/ms).toFixed(2)+"×","vs. baseline")}${stat(match+"/256","GPU token matches")}</div>
      <div><p>GPU results · ${equality(other,k,data)}</p>
      <div class="row">${i?btn("compare","Compare GPU tokens","solid"):""}${i?btn("pairRace","Race pair","secondary"):""}${link("guide","LPD & methods","quiet")}</div></div>`;
    const preview=$("methodPanel").querySelector("img");
    if(!outputs)preview.dataset.subject=record.cid;
    preview.src=runImage(other);
    if($("compare"))$("compare").onclick=()=>{reading=id;go("difference")};
    if($("pairRace"))$("pairRace").onclick=()=>chooseCompare(id);
  }
  const selected=()=>items.findIndex(item=>item.id===ids[methodIndex]);
  all("[data-method]").forEach((b,i)=>b.onclick=()=>show(i));
  show(Math.max(0,selected()));
  swipe($("methodPanel"),d=>show((selected()+d+items.length)%items.length));
  let t=max;
  let grid=false;
  function frame(n){
    t=n;slide("clock",n);text("clockLabel",n.toFixed(1)+" ms");
    items.forEach(({ms},i)=>{
      if(grid) {
        const r=items[i].row;
        const [lo,hi]=progressAt(r,layout,n,data.boundary);
        drawGrid("film"+i,runImage(r),layout,lo);
        const done=n>=r.total;
        $("film"+i).parentNode.classList.toggle("finished",done);
        text("state"+i,done?"Ready":lo===layout.n?"Decoding":layout.offsets[lo]+(lo!==hi?"–"+layout.offsets[hi]:"")+" / 256");
      }
      const el=$("moving"+i);
      el.style.width=100*Math.min(n,ms)/max+"%";el.classList.toggle("complete",n>=ms);
    });
  }
  watch("clock",n=>{stop();frame(n)});
  $("play").onclick=()=>{
    if(anim){stop();return}
    if(t>=max-0.1)t=0;
    play(t,max,(max-t)/max*5200,frame,()=>{$("play").innerHTML=ico("again")+"Replay"},$("play"));
  };
  function view(on) {
    grid=on;
    $("numbers").hidden=grid;$("film").hidden=!grid;
    text("viewNine",grid?"Timings":gridName);
    document.querySelector(".lede p").textContent=describe(grid);
    frame(t);
  }
  $("viewNine").onclick=()=>view(!grid);
  all("[data-watch]").forEach((b,i)=>b.onclick=()=>{view(false);show(i)});
  currentDraw=()=>frame(t);
  view(outputs && goAuto && reduced.matches);
  if(chapter>=0){
    let stage=-1;
    chapterFrame=seconds=>{
      const viewID=seconds<5.4?0:1;
      if(stage!==viewID||grid!==(viewID===0)){
        stage=viewID;view(!stage);
        if(stage)show(items.indexOf(fastest));
      }
      const clock=Math.min(1,seconds/3.8)*max;
      if(clock!==t)frame(clock);
    };
  }else if(goAuto&&!reduced.matches){view(true);$("play").click()}
}
