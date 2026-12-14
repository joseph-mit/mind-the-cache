"use strict";

const sections=[
  ["Generate", [["race","Race"],["proof","Image pairs"],["study","H20 study"],["runs","Saved runs"]]],
  ["Understand",[["nine","All nine"],["guide","LPD & methods"],["cache","Cache writes"],["activity","GPU activity"],["payback","Setup cost"]]],
  ["Compare",[["difference","First difference"],["pairs","Close-up"],["retriever","Split attention"],["throughput","Throughput"],["sweep","Batch sizes"]]],
  ["Explore",[["transfer","GPU choice"],["tile","Tile size"],["context","Context"],["budget","Time limit"],["search","Search"]]]
];
const repository='<a class="repoLink" href="https://github.com/joseph-mit/mind-the-cache" target="_blank" rel="noopener">Source code</a>';
const route=sections.flatMap(([,items])=>items);
const sectionRoute=page=>route.some(([key])=>key===page);
const visited=new Set();
const pages={home, race, study:race, proof, runs, guide, cache, activity, payback, nine, difference, pairs, retriever, throughput, sweep, transfer, tile, context, budget, search, results, findings};
const names={...Object.fromEntries(STUDY.grid),88:"Scarlet macaw",96:"Toco toucan",437:"Lighthouse",33:"Sea turtle"};
const featured=[292,258,88,96,33,437];
let firstVisit=!location.hash||location.hash==="#home";
let subject=292, page="home", section=0, goAuto=false;
const visualSource=()=>PORTRAITS[subject];
const photoLabel=()=>esc(names[subject])+" · Photo illustration";
const tabLabel=(key,label)=>key==="nine" && record.rows.length<ids.length?"Timings":label;

// Each chapter controls the same charts and recorded samples as its interactive view.
const overview=[
  ["race","Race"],["guide","LPD"],["cache","Cache"],["nine","All nine"],["activity","GPU time"],["payback","Setup"],["difference","Tokens"]
];
const further=[["throughput","Batches"],["transfer","GPUs"],["tile","Tiles"],["context","Context"],["search","Search"]];
let chapters=overview, chapterStarts=prefix([8,9,8,9,8,9,9]), tourLength=60;
let chapter=-1, chapterFrame=null, tourClock=0, elapsed=0, playing=false;
function pauseTour(reason="Paused"){
  playing=false;
  cancelAnimationFrame(tourClock);
  document.body.classList.remove("touring");
  if($("pauseTour")){
    $("pauseTour").innerHTML=ico("play")+"Resume demo";
    text("timeLeft",reason);
  }
}
function resumeTour(carry=0){
  if(chapter<0 || !chapterFrame || playing)return;
  stop();
  playing=true;
  document.body.classList.add("touring");
  $("pauseTour").innerHTML=ico("pause")+"Pause demo";
  const chapterLength=chapterStarts[chapter+1]-chapterStarts[chapter];
  const start=performance.now()-elapsed*1000-carry;
  let lastSecond=-1;
  function tick(now){
    if(!playing)return;
    elapsed=clamp((now-start)/1000,0,chapterLength);
    if(elapsed>=chapterLength){openChapter(chapter+1,false,start+1000*chapterLength);return}
    const second=Math.floor(elapsed);
    if(second!==lastSecond){
      text("timeLeft","Next in "+(chapterLength-second)+" s");
      lastSecond=second;
    }
    $("tourProgress").value=chapterStarts[chapter]+elapsed;
    chapterFrame(elapsed*10/chapterLength);
    tourClock=requestAnimationFrame(tick);
  }
  tick(performance.now());
}
function openChapter(index,paused=false,due=null){
  if(index<0){go("home");return}
  if(index>=chapters.length){go("findings");return}
  if(sourceMode!=="recorded")useRecording();
  if(index===0)compareID=null;
  if(chapters[index][0]==="difference"){reading="fused_reader"}
  go(chapters[index][0],false,index);
  if(paused)chapterFrame(10);
  else resumeTour(due===null?0:Math.min(500,performance.now()-due));
}
function startFurther(){
  chapters=further;chapterStarts=prefix(further.map(()=>10));tourLength=chapterStarts.at(-1);
  useRecording();openChapter(0);
}
function startTour(){
  chapters=overview;chapterStarts=prefix([8,9,8,9,8,9,9]);tourLength=chapterStarts.at(-1);
  useRecording();
  openChapter(0);
}
function go(next,auto=false,index=-1,fromHistory=false) {
  closeIntro();
  showingStudy=next==="study";
  if(!Object.hasOwn(pages,next))next="home";
  const continuing=chapter>=0 && (index>=0 || next==="findings");
  pauseTour();
  if($("modal").open)closePop();
  stop();
  currentDraw=null;chapterFrame=null;chapter=index;elapsed=0;
  goAuto=auto;
  page=next;
  if(sectionRoute(next))visited.add(next);
  section=sections.findIndex(([,items])=>items.some(([k])=>k===page));
  all("#chapters button").forEach((button,i)=>{
    if(page==="home"?i===0:section>=0&&i===section+1)button.setAttribute("aria-current","true");
    else button.removeAttribute("aria-current");
  });
  $("main").className=showingStudy?"race":page;
  document.body.className=page==="home"?"cover":"";
  if(!fromHistory && location.hash!=="#"+next){
    try{history[continuing||!location.hash?"replaceState":"pushState"](null,"","#"+next)}
    catch{location.hash=next}
  }
  showSource();
  pages[page]();
  footer();
  window.scrollTo(0,0);
  $("main").focus({preventScroll:true});
}
function highlights(){
  const r=recordings.get(subject),b=r.rows[0],f=r.rows.find(x=>x.id==="fused_reader");
  const changed=compareIDs(b.tokens[0],f.tokens[0],schedule(r.groups,r.order)).changed.length;
  return `<div class="highlights">
    ${link("activity","<b>3.81×</b><span>vs. eager PyTorch<strong>See GPU replay →</strong></span>")}
    ${link("search","<b>9.5%</b><span>less time per image<strong>LLM search →</strong></span>")}
    ${link("proof","<b>50,000</b><span>image pairs tested<strong>Check quality →</strong></span>")}
    ${link("difference","<b>"+changed+"</b><span>tokens changed<strong>With fusion →</strong></span>")}
  </div>`;
}
function footer(){
  if(page==="home"){
    $("foot").innerHTML=highlights();
    return;
  }
  if(page==="findings"){
    $("foot").innerHTML=`<div class="footrow">${link("home","Home","quiet")}${link("guide","LPD & methods","quiet")}${link("cache","Follow a patch","solid forward")}</div>`;
    return;
  }
  if(page==="results"){
    const next=route.find(([k])=>!visited.has(k));
    $("foot").innerHTML=`<div class="footrow">
      ${link("home","Home","quiet")}
      <span class="visitCount">${visited.size} of ${route.length} explored</span>
      ${next?link(next[0],"Next · "+next[1],"solid forward"):btn("forward",ico("play")+"Watch again","solid forward")}
    </div>`;
    if($("forward"))$("forward").onclick=startTour;
    return;
  }
  const i=route.findIndex(([k])=>k===page);
  const guided=chapter>=0;
  const [next,label]=guided?(chapters[chapter+1]||["findings","Results"]):(route[i+1]||["results","Experiments"]);
  const back=guided?chapter>0:i>0;
  const bar=guided?`<div class="tourControls">
    <span class="tourStep">${chapters===further?"GPUs &amp; batches":"Demo"} · ${chapter+1} of ${chapters.length}</span>
    ${btn("pauseTour",ico("play")+"Resume demo","pauseTour")}
    <progress id="tourProgress" max="${tourLength}" value="${chapterStarts[chapter]}" aria-label="Tour progress"></progress>
    <span id="timeLeft">Paused</span>
  </div>`:`<span class="routeCount">${sections[section][0]} · ${i+1} of ${route.length}</span>`;
  $("foot").innerHTML=`<div class="footrow">
    ${btn("back",back?"Previous":"Home","quiet")}${bar}
    ${btn("forward","Next · "+tabLabel(next,label),"solid forward")}
  </div>`;
  $("back").onclick=()=>guided?openChapter(chapter-1):go(back?route[i-1][0]:"home");
  $("forward").onclick=()=>{
    if(guided)openChapter(chapter+1);
    else{if(next==="difference"){reading="fused_reader"}go(next,true)}
  };
  if(guided)$("pauseTour").onclick=()=>playing?pauseTour():resumeTour();
}
function screen(title,description,tag,html,tools="",noteKey=showingStudy?"race":page) {
  const items=sections[section][1];
  const tabs=items.map(([k,label])=>link(k,tabLabel(k,label),page===k?"sel":"")).join("");
  $("main").innerHTML=`<div class="screen">
    <nav class="sections" aria-label="${sections[section][0]} experiments">${tabs}</nav>
    <div class="lede"><div><h1>${title}</h1><p>${description}</p></div>${tools}</div>
    <div class="visual">${html}</div>
    <div class="provenance"><span>${tag}</span>${notes[noteKey]?note(noteKey):repository}</div></div>`;
  document.querySelector(".sections .sel").setAttribute("aria-current","step");
}
// The gallery artwork illustrates the four topics. Experiments use the selected GPU run.
function results(){
  const artwork=[292,88,258,437].map(k=>PORTRAITS[k]);
  const actions={
    race:"Watch the race",proof:"Check all 65,536 pixels",study:"See the 33.1% saving",runs:"Choose a recording",
    nine:record.rows.length===ids.length?"See all nine methods":"Compare this run’s methods",guide:"Learn how LPD works",cache:"Follow a patch into memory",activity:"See why replay is 3.81× faster",payback:"When does setup pay off?",
    difference:"Find the first change",pairs:"Inspect a patch",retriever:"Test split attention",throughput:"Race 1 vs. 64 images",sweep:"Try seven batch sizes",
    transfer:"See when fusion wins",tile:"Cross the 32-row limit",context:"Regroup the patches",budget:"Fit more steps in 217 ms",search:"See which edits won"
  };
  const icons={proof:"check",study:"chip",runs:"grid",guide:"play",cache:"stack",activity:"chip",payback:"again",
    pairs:"full",retriever:"stack",throughput:"stack",sweep:"grid",tile:"grid",context:"stack",budget:"again",search:"tune"};
  const visitedMark=k=>visited.has(k)?`<span class="seen" aria-label="Explored">${ico("check")}</span>`:"";
  const title="What would you like to see?";
  const summary="Watch how we sped up one image, then see how the winner changes with the GPU and batch size.";
  $("main").innerHTML=`<div class="screen catalog">
    <div class="bar"><div><h1>${title}</h1><p>${summary}</p></div><div class="row tours">${btn("watchAgain",ico("play")+"Watch the demo · 60 s","solid")}${btn("deeper",ico("play")+"GPUs &amp; batches · 50 s","secondary")}</div></div>
    <div class="collection">${sections.map(([heading,items],i)=>{
      const first=items[0][0];
      return `<section aria-label="${heading}">
        <button class="feature" data-go="${first}">
          <img src="${artwork[i]}" alt="">
          <span class="chapterName">${heading}</span>
          <span class="chapterAction">${actions[first]} ${ico("play")}</span>
        </button>
        <div class="shortcuts">${items.slice(1).map(([k])=>link(k,
          ico(icons[k])+`<span>${actions[k]}</span>`+(visitedMark(k)||'<b aria-hidden="true">›</b>'),"shortcut")).join("")}</div>
      </section>`;
    }).join("")}</div>
    <div class="provenance"><span>Selected run · ${esc(runSubject(record))} · ${record.groups.length} steps</span>${repository}</div>
  </div>`;
  $("watchAgain").onclick=startTour;
  $("deeper").onclick=startFurther;
}

function findings(){
  const r=recordings.get(subject);
  const base=r.rows[0],win=r.rows.find(x=>x.id==="ml_patch");
  const fused=r.rows.find(x=>x.id==="fused_reader");
  const diff=compareIDs(base.tokens[0],fused.tokens[0],schedule(r.groups,r.order));
  const start=earliest(diff.counts);
  const speed=(base.total/win.total).toFixed(2);
  const extras=chapters===further;
  const cards=extras?[
    ["sweep","16 → 24","Fusion gives way to direct reading","Compare all seven batch sizes"],
    ["budget","217 ms","The faster cache fits four more steps","Set your own time limit"],
    ["payback","6 requests","Replay overtakes the prepared sampler","Compare total waiting time"],
    ["study","33.1%","Less time with the revised cache","Separate their contributions"]
  ]:[
    ["proof","6 of 6","Range writes kept every pixel","Check the six recordings"],
    ["pairs","Step "+start,"First change with fused attention","See where it happened"],
    ["tile","32 → 33","One row doubles the space reserved","Change the size of a GPU tile"],
    ["search","10.1%","Search beat the best hand edit at 32 steps","See the two winning edits"]
  ];
  $("main").innerHTML=`<div class="screen finale">
    <div class="ending">
      <div class="endingPhoto"><img data-subject="${subject}" src="${visualSource()}" alt="${names[subject]} illustration"><span>${photoLabel()}</span></div>
      <div class="takeaway">
        <div class="eyebrow"><i></i>${extras?"Hardware and workload":"Your race · "+names[subject]}</div>
        <h1>${extras?"The fastest method depends on the job.":speed+"× as fast. Every pixel matched."}</h1>
        <p>${extras?"At 24 images per batch, fusion saved 18.0% on the A100 and took 7.2% longer on the H20. Benchmark both readers on the GPU you plan to use.":"The search winner cut the wait from "+two(base.total)+" to "+two(win.total)+" ms. A different change, fusing attention, altered "+diff.changed.length+" of 256 predictions."}</p>
        <div class="row">${btn("continueDemo",ico("play")+(extras?"Replay the race · 60 s":"GPUs &amp; batches · 50 s"),"solid")}
        ${link("results","All experiments","secondary")}</div>
        <small>${extras?"One GPU at a time · Compare identical workloads within each experiment":"Recorded on "+gpuLabel(r)+" · 32 steps · One image per method"}</small>
      </div>
    </div>
    <div class="followUps">${cards.map(([key,number,label,action])=>link(key,`<strong>${number}</strong><b>${label}</b><span>${action} →</span>`,"followUp")).join("")}</div>
  </div>`;
  $("continueDemo").onclick=extras?startTour:startFurther;
}

function enableLive(){
  const button=$("quick");
  if(!button)return;
  button.innerHTML=ico("chip")+"Race nine live";
  button.onclick=()=>{
    const {seed,cfg,temperature,top_k}=recordings.get(subject);
    settings={cid:subject,seed,cfg,temperature,top_k,batch_size:1,repeats:1};
    runGPU(true);
  };
}
// The opening runs once per visit. Its two comparisons stay on Home.
let closeIntro=()=>{};
function showIntro(){
  closeIntro();
  const panel=document.createElement("section");
  panel.id="cinema";
  panel.setAttribute("aria-label","Mind the Cache introduction");
  panel.innerHTML=`<div class="titleScene">
    <div class="titleShot" data-class="${subject}"><img alt="${names[subject]} photograph" src="${PORTRAITS[subject]}"></div>
    <div class="titleCopy">
      <div class="eyebrow"><i></i>Mind the Cache · MIT TinyML</div>
      <h1>We made <em>LPD</em> faster.</h1>
      <p>In Locality-aware Parallel Decoding (LPD), updating GPU memory took longer than computing attention. We found a way to plan the writes before drawing a single patch.</p>
      <p class="titleScope">We tested <strong>nine implementations</strong> and checked image quality on <strong>50,000 pairs</strong>.</p>
      <div class="titleFigures">
        <div><b>33.1%</b><span>less time per image<br>than released LPD</span></div>
        <div><b>3.81×</b><span>as fast as eager PyTorch<br>with GPU replay</span></div>
      </div>
      <small>Both tests measured time per image on an NVIDIA H20, excluding setup.</small>
      <div class="row">
        ${btn("startMovie",$("begin").innerHTML,"bright",'aria-label="Watch the demo · 60 s"')}
        ${btn("skipTitle","Go to home →","glass")}
      </div>
    </div>
    <span class="titleEnd" aria-hidden="true"></span>
  </div>`;
  const underneath=[$("main"),$("foot"),document.querySelector("header")];
  const wasFocused=document.activeElement?.id==="replayIntro";
  underneath.forEach(el=>el.inert=true);
  $("frame").append(panel);
  $("startMovie").onclick=startTour;
  if(wasFocused)$("startMovie").focus({preventScroll:true});
  let timer=0,remaining=5600,start=0;
  function visibility(){
    clearTimeout(timer);
    if(start)remaining-=performance.now()-start;
    panel.classList.toggle("frozen",document.hidden);
    start=document.hidden?0:performance.now();
    if(!document.hidden)timer=setTimeout(finish,Math.max(0,remaining));
  }
  function finish(){
    clearTimeout(timer);
    document.removeEventListener("visibilitychange",visibility);
    panel.remove();
    underneath.forEach(el=>el.inert=false);
    closeIntro=()=>{};
    if(wasFocused)$("replayIntro")?.focus({preventScroll:true});
  }
  closeIntro=finish;
  $("skipTitle").onclick=finish;
  document.addEventListener("visibilitychange",visibility);
  visibility();
}
function home() {
  const welcome=firstVisit;
  firstVisit=false;
  const chosen=recordings.get(subject);
  const order=schedule(chosen.groups,chosen.order);
  if(sourceMode==="recorded"&&record!==chosen)useRecording();
  $("main").innerHTML=`<div class="hero">
    <div class="hero-art"><div class="portrait" data-class="${subject}">
      <img id="subjectPhoto" alt="${names[subject]}" src="${PORTRAITS[subject]}">
      <div class="dissolve" aria-hidden="true">${range(256).map(i=>`<i style="--step:${order.when[i]}"></i>`).join("")}</div>
      <div class="signature"><div id="artlabel"></div>${slider("portraitStep",1,order.n,order.n,"Reveal the photograph in prediction order")}</div>
    </div></div>
    <div class="intro">
      <div class="eyebrow"><i></i>MIT TinyML · Image generation</div>
      <div class="opening">
      <div class="openingText">
      <h1>We made LPD faster.<br><em>33.1% less time per image.</em></h1>
      <p><a href="https://arxiv.org/abs/2507.01957" target="_blank" rel="noopener">Locality-aware Parallel Decoding (LPD)</a> predicts distant patches together. We noticed that their memory slots are consecutive. Two addresses tell the GPU where to write the entire group.</p>
      <p class="discovery">We built ${link("transfer","two attention kernels","evidenceLink")} and replayed GPU operations across images. Our ${link("search","LLM search","evidenceLink")} beat the best of eight handwritten versions.</p>
      <div class="scorecard">
        ${btn("originalScore",'<span>Released LPD → our cache</span><strong>242.49 → 162.27 ms</strong>')}
        ${link("activity",'<span>Eager PyTorch → our replay</span><strong>223.37 → 58.66 ms</strong>')}
      </div>
      <p class="condition">Both tests measured time per image on an NVIDIA H20, excluding setup.</p>
      </div></div>
      <div class="beginDemo" role="group" aria-label="Watch or explore">
        <div class="coverFilms">
          ${btn("begin",'<span class="playDisc">'+ico("play")+'</span>Watch the demo<span class="duration">60 s</span>',"bright",'aria-label="Watch the demo · 60 s"')}
          ${btn("deeper",ico("play")+'GPUs &amp; batches<span class="duration">50 s</span>',"",'aria-label="GPUs &amp; batches · 50 s" title="Compare 1 and 64 images, switch GPUs and see which changes saved time."')}
        </div>
        <div class="coverLinks">
          ${btn("quick",ico("stack")+"Race all nine")}
          ${link("results",ico("grid")+route.length+" experiments")}
          ${btn("replayIntro",ico("again")+"Replay intro")}
        </div>
      </div>
      <div class="choose"><span>${sourceMode==="recorded"?"Choose a subject":"Recorded subjects"}</span><strong>${names[subject]}</strong></div>
      <div class="subjects" role="group" aria-label="Choose a subject">${featured.map(k=>`<button data-photo="${k}" title="${names[k]}" aria-pressed="${String(subject)===String(k)}" aria-label="${names[k]}"><img alt="" src="${PORTRAITS[k]}"></button>`).join("")}</div>
    </div>
    </div>`;
  $("deeper").onclick=startFurther;
  function reveal(v){
    let n=Math.round(v);
    text("artlabel",names[subject]+"  ·  Photo  /  "+order.offsets[n]+" of 256 patches");
    slide("portraitStep",n,`Step ${n} of ${order.n}`);
    all(".dissolve i").forEach((cell,i)=>cell.classList.toggle("revealed",order.when[i]<=n));
  }
  function animate(){
    stop();
    if(reduced.matches){reveal(order.n);return}
    reveal(3);
    play(3,order.n,2100,reveal);
  }
  $("replayIntro").onclick=showIntro;
  $("originalScore").onclick=showStudy;
  all("[data-photo]").forEach(el=>el.onclick=()=>selectSubject(el.dataset.photo));
  watch("portraitStep",v=>{stop();reveal(v)});
  $("begin").onclick=startTour;
  if($("quick"))$("quick").onclick=()=>{useRecording();go("nine",true)};
  if(backend)enableLive();
  if(welcome){
    reveal(order.n);
    showIntro();
  }else animate();
}
function selectSubject(k) {
  subject=Number(k);
  settings.cid=Number(k);
  settings.seed=defaultSeed(settings.cid);
  useRecording();
  go("home");
}
let raceCount=3;
function gallery(){
  raceCount=page==="nine"?9:3;
  go("runs");
}
function runs(){
  screen("Choose a recorded race",
    "Choose a photo to follow the order of the patches. Each race uses the timings and predictions from a GPU run for that subject.",
    "RTX PRO 6000 Blackwell Max-Q · 32 steps · One image per method",`
    <div class="recordGrid">${featured.map(k=>`<button data-pick="${k}">
      <img src="${PORTRAITS[k]}" data-subject="${k}" alt=""><span>${names[k]} <b>▶</b></span></button>`).join("")}</div>
    <div class="bar runFiles"><span>Have a recording of your own?</span>${btn("savedRuns","Open or save a run","secondary")}</div>`,
    segment("recordCount",[[3,"Three methods"],[9,"All nine"]],raceCount,"Methods to race"));
  bindSegment("recordCount",v=>{raceCount=+v});
  $("savedRuns").onclick=sourceDialog;
  all("[data-pick]").forEach(b=>b.onclick=()=>{
    subject=Number(b.dataset.pick);
    settings.cid=subject;settings.seed=defaultSeed(settings.cid);
    useRecording();go(raceCount===9?"nine":"race",true);
  });
}
function proof() {
  const list=featured;
  const checks=list.map(id=>{
    const {rows}=recordings.get(id);
    const a=rows[0],b=rows.find(r=>r.id==="ranged_writes");
    return {matches:a.tokens[0].filter((token,p)=>token===b.tokens[0][p]).length,
      same:a.hashes[0]===b.hashes[0]};
  });
  const matched=checks.filter(c=>c.same&&c.matches===256).length;
  let i=list.indexOf(subject);
  screen("Range writes preserved every pixel",
    "We replaced indexed writes with range writes. The photos identify the six subjects. For each one, we compared the model’s token IDs and the decoded RGB values from both runs.",
    "Recorded · RTX PRO 6000 Blackwell Max-Q · 32 steps · One image per request",`
    <div class="split proofview">
      <div class="contact" role="group" aria-label="Choose a recorded subject">
        ${list.map((k,j)=>`<button data-check="${j}" aria-label="${names[k]}"><img src="${PORTRAITS[k]}" data-subject="${k}" alt=""></button>`).join("")}
      </div>
      <div class="explain">
        <h2>${matched} of ${list.length} pairs matched exactly.</h2>
        <div class="stats">${stat(number(sum(checks.map(c=>c.matches))),"matching token IDs") + stat(number(list.length*65536),"pixels checked")}</div>
        <div class="inspection">
          <button id="advanceImage" aria-label="Show next subject"><img id="proofImg" alt=""></button>
          <div aria-live="polite">
            <small id="proofIndex"></small>
            <h3 id="proofName"></h3>
            <p><span id="pixelCheck"></span></p>
            ${btn("nextImage","Next subject","quiet")}
          </div>
        </div>
        <p class="pairnote"><strong>Quality at scale.</strong> In a separate test, all 2,048 numbers used to score image quality matched for each of 50,000 image pairs.</p>
      </div>
    </div>`);
  function choose(j,activate=true) {
    i=(j+list.length)%list.length;
    if(activate){
      subject=list[i];
      settings.cid=subject; settings.seed=defaultSeed(subject);
      useRecording();
    }
    $("proofImg").src=visualSource();
    $("proofImg").dataset.subject=subject;
    text("pixelCheck",checks[i].matches+" of 256 tokens match. "+(checks[i].same?"All 65,536 pixels match.":"The decoded pixels differ."));
    $("proofImg").alt=names[list[i]];
    text("proofName",names[list[i]]);
    text("proofIndex","Photo illustration · "+(i+1)+" of "+list.length);
    all("[data-check]").forEach((b,k)=>b.setAttribute("aria-pressed",String(k===i)));
  }
  all("[data-check]").forEach((b,j)=>b.onclick=()=>choose(j));
  $("nextImage").onclick=$("advanceImage").onclick=()=>choose(i+1);
  swipe($("proofImg"),d=>choose(i+d));
  choose(i<0?0:i,false);
}
function swipe(el,fn) {
  let start;
  el.ontouchstart=e=>{start=e.changedTouches[0]};
  el.ontouchend=e=>{
    const last=e.changedTouches[0];
    if(!start)return;
    const dx=last.clientX-start.clientX;
    if(Math.abs(dx)>45 && Math.abs(dx)>Math.abs(last.clientY-start.clientY)*1.5)fn(dx<0?1:-1);
  };
}

function guide(){
  const summary={
    baseline:"Give the GPU a list of cache addresses.",
    ranged_writes:"Write each group as a range of consecutive rows.",
    hh_layout:"Group tokens by attention head for both writing and reading.",
    hn_layout:"Write by head, then copy into token order for reading.",
    ml_patch:"Combine writes and plan each step’s offsets on the CPU.",
    final_query_only:"Skip outputs the last layer never uses.",
    split_unified_fixed:"Process earlier patches and new positions separately in one kernel.",
    direct_reader:"Read temporary values where they were computed.",
    fused_reader:"Compute temporary values inside the kernel that reads them."
  };
  screen("How LPD draws an image",
    "Locality-aware Parallel Decoding (LPD) predicts a group of patches at a time. Each patch gets a code called a token. A cache stores clues from earlier groups. A decoder turns the 256 tokens into pixels.",
    (showOutput()?"Baseline · "+imageLabel()+" · "+esc(runSubject(record)):photoLabel())+' · <a class="repoLink" href="https://arxiv.org/abs/2507.01957" target="_blank" rel="noopener">Original LPD paper</a>',`
    <div class="primer">
      <div class="progression">
        ${[6,12,17,20].map(n=>`<div>${board("example"+n,"Illustration at step "+n)}<span>Step ${n}</span></div>`).join("")}
        <div class="idea"><strong>Our contribution</strong><p>LPD sets the order in advance. We use it to plan cache writes and replay the GPU operations for new images.</p></div>
      </div>
      <div class="glossary">${ids.map(id=>`<button data-explain="${id}"><strong>${methods[id][0]} ›</strong><span>${summary[id]}</span></button>`).join("")}</div>
    </div>`,link("nine","Compare times","secondary"));
  const data=record,layout=schedule(data.groups,data.order);
  const stages=[6,12,17,20];
  const checkpoints=stages.map(n=>Math.max(1,Math.round(n*layout.n/20)));
  const image=runImage(ref());
  stages.forEach((n,i)=>{
    const title="Step "+checkpoints[i];
    const canvas=$("example"+n);
    canvas.setAttribute("aria-label",title);
    canvas.nextElementSibling.textContent=title;
  });
  currentDraw=()=>stages.forEach((n,i)=>drawGrid("example"+n,image,layout,checkpoints[i]));
  if(chapter>=0)chapterFrame=t=>{
    const focus=Math.min(3,Math.floor(t/2));
    stages.forEach((n,i)=>$("example"+n).classList.toggle("inFocus",i===focus));
  };
  currentDraw();
  all("[data-explain]").forEach(b=>b.onclick=()=>{
    const id=b.dataset.explain;
    if(!rowFor(id)){
      pop(methods[id][0],`<p>${methods[id][1]}</p><p>This method was not timed in the selected run.</p>`+
        (backend?btn("measureAll","Run all nine","solid"):""));
      if($("measureAll"))$("measureAll").onclick=extendRun;
      return;
    }
    methodIndex=ids.indexOf(id);go("nine");
  });
}
function fullscreen(){
  if(document.fullscreenElement)document.exitFullscreen();
  else if(document.documentElement.requestFullscreen)document.documentElement.requestFullscreen().catch(()=>pop("Full screen", "<p>Choose Full Screen in your browser’s View menu, or press Control + ⌘ + F on Mac or F11 on Windows.</p>"));
  else pop("Full screen", "<p>Choose Full Screen in your browser’s View menu, or press Control + ⌘ + F on Mac or F11 on Windows.</p>");
}
function labelFullScreen(){
  const name=document.fullscreenElement?"Exit full screen":"Full screen";
  $("full").innerHTML=ico("full")+name;
  $("full").title=name+" (F)";
}
labelFullScreen();
$("full").onclick=fullscreen;
$("index").innerHTML=ico("grid")+'<span class="indexName">All '+route.length+' experiments</span><span class="indexMini">All '+route.length+'</span><span class="navArrow" aria-hidden="true">→</span>';
$("gpu").innerHTML=ico("chip")+"Live GPU";
$("gpu").onclick=()=>openSettings(false);
$("dismiss").onclick=closePop;
$("dismiss").innerHTML=ico("close");
$("modal").addEventListener("click",e=>{if(e.target===$("modal"))closePop()});
document.addEventListener("click",e=>{
  const b=e.target.closest("[data-go],[data-note]");
  if(!b)return;
  if(b.dataset.go){
    if(b.dataset.go==="race")compareID=null;
    if(b.dataset.go==="pairs" && page==="findings")reading="fused_reader";
    // The fusion statistic on Home always describes the featured recording.
    if(page==="home" && b.closest(".highlights") && b.dataset.go==="difference")useRecording();
    if(b.dataset.go==="difference" && !["pairs","retriever","difference"].includes(page))reading="fused_reader";
    go(b.dataset.go,["race","nine","difference","study","activity"].includes(b.dataset.go))
  }
  else pop("Measurement details",notes[b.dataset.note]());
});
function takeControl(e){
  if(e.target.closest('#pairView,#saveRace,.switch [aria-pressed="true"]'))return;
  if(playing && e.isTrusted && e.target.closest("main button:not([data-go]), main canvas[tabindex], main input, main select, [data-slot]"))pauseTour("Exploring");
}
for(const event of ["click","input","change"])document.addEventListener(event,takeControl,true);
let resumeOnReturn=false;
document.addEventListener("visibilitychange",()=>{
  if(document.hidden){
    resumeOnReturn=playing;
    if(playing)pauseTour();
  }else if(resumeOnReturn){
    resumeOnReturn=false;
    resumeTour();
  }
});
document.addEventListener("keydown",e=>{
  if(e.altKey||e.ctrlKey||e.metaKey||$("modal").open||e.target.closest("input,select,textarea,canvas"))return;
  if(e.key==="f"||e.key==="F")fullscreen();
  if($("cinema")){
    if(e.key==="Escape")closeIntro();
    else if(e.key==="ArrowRight"||e.key===" "&&!e.target.closest("button")){e.preventDefault();startTour()}
    return;
  }
  if(e.key===" "&&!e.target.closest("button")){
    e.preventDefault();($("pauseTour")||$("play")||$("begin"))?.click();
  }
  if(e.key==="ArrowRight")($("forward")||$("begin"))?.click();
  if(e.key==="ArrowLeft")$("back")?.click();
});
document.addEventListener("fullscreenchange",()=>{labelFullScreen();requestAnimationFrame(fitWindow)});
window.addEventListener("popstate",()=>go(location.hash.slice(1)||"home",false,-1,true));
// Preserve the full experiment on short projectors and split screens.
function fitWindow(){
  const w=document.documentElement.clientWidth,h=window.innerHeight;
  const stacked=w<=680 && h>=w;
  // Scale the entire composition, including the header, on large displays.
  const large=Math.max(1,Math.min(w/1512,h/884));
  const scale=Math.min(large,w/(stacked?386:830),h/(stacked?784:650));
  const el=$("frame").style;
  el.setProperty("--frame-scale",scale);
  el.setProperty("--frame-height",h/scale+"px");
  el.setProperty("--frame-width",w/scale+"px");
  el.setProperty("--scene-width",Math.min(w/scale,1650)+"px");
  el.setProperty("--scene-height",h/scale+"px");
}
window.addEventListener("resize",fitWindow);
fitWindow();
go(location.hash.slice(1)||"home");
checkBackend();
