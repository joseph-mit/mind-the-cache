"use strict";

const sections=[
  ["Generate", [["home","Subjects"],["race","Three-way race"],["proof","Image pairs"],["runs","Saved runs"]]],
  ["Understand",[["nine","All nine"],["guide","LPD & methods"],["cache","Cache writes"],["activity","GPU activity"],["payback","Setup cost"]]],
  ["Compare",[["difference","First difference"],["pairs","Close-up"],["throughput","Batches"]]],
  ["Explore",[["transfer","GPU choice"],["tile","Tile size"],["context","Context"],["budget","Time limit"],["search","Search"]]]
];
const repository='<a class="repoLink" href="https://github.com/joseph-mit/mind-the-cache" target="_blank" rel="noopener">Source code</a>';
const route=sections.flatMap(([,items])=>items);
const pages={home, race, proof, runs, guide, cache, activity, payback, nine, difference, pairs, throughput, transfer, tile, context, budget, search, results};
const subjects={portrait:"Tiger", ...Object.fromEntries(STUDY.grid)};
const names={...subjects,88:"Scarlet macaw",437:"Lighthouse",33:"Sea turtle"};
const featured=["portrait",258,88,96,33,437];
const preview=k=>recordings.get(cidFor(k)).rows[0].images[0];
const coverPhoto=k=>k==="portrait"?photos.portrait:Number(k)===88?preview(k):PORTRAITS[k]??preview(k);
const cidFor=k=>k==="portrait"?292:Number(k);
let subject="portrait", page="home", section=0, goAuto=false;

// Each chapter controls the same charts and recorded samples as its interactive view.
const chapters=[
  ["race","Race"],["nine","All nine"],["guide","LPD"],["cache","Cache"],["activity","GPU time"],["payback","Setup"],["difference","Tokens"]
];
const chapterStarts=prefix([8,9,8,9,8,9,9]);
const tourLength=chapterStarts.at(-1);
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
  if(index>=chapters.length){go("results");return}
  if(sourceMode!=="recorded")useRecording();
  if(index===0)compareID=null;
  if(chapters[index][0]==="difference"){useLast=true;reading="fused_reader"}
  go(chapters[index][0],false,index);
  if(paused)chapterFrame(10);
  else resumeTour(due===null?0:Math.min(500,performance.now()-due));
}
function startTour(){
  useRecording();
  openChapter(0);
}
function go(next,auto=false,index=-1) {
  showingStudy=next==="study";
  if(!showingStudy && !Object.hasOwn(pages,next))next="home";
  const continuing=chapter>=0 && (index>=0 || next==="results");
  pauseTour();
  if($("modal").open)closePop();
  stop();
  currentDraw=null;chapterFrame=null;chapter=index;elapsed=0;
  goAuto=auto;
  page=showingStudy?"race":next;
  section=sections.findIndex(([,items])=>items.some(([k])=>k===page));
  all("#chapters button").forEach((button,i)=>{
    if(page==="home"?i===0:section>=0&&i===section+1)button.setAttribute("aria-current","true");
    else button.removeAttribute("aria-current");
  });
  $("main").className=page;
  document.body.className=page==="home"?"cover":"";
  if(location.hash!=="#"+next){
    try{history[continuing?"replaceState":"pushState"](null,"","#"+next)}
    catch{location.hash=next}
  }
  showSource();
  pages[page]();
  footer();
  window.scrollTo(0,0);
  $("main").focus({preventScroll:true});
}
function highlights(){
  return `<div class="highlights">
    ${btn("cacheStudy","<b>33.1%</b><span>less time with the revised cache</span>")}
    ${link("activity","<b>3.81×</b><span>faster with replay on H20</span>")}
    ${link("proof","<b>6/6</b><span>pixel matches with range writes</span>")}
  </div>`;
}
function footer(){
  if(page==="home"){
    $("foot").innerHTML=highlights();
    $("cacheStudy").onclick=showStudy;
    return;
  }
  const i=route.findIndex(([k])=>k===page);
  const guided=chapter>=0;
  const [next,label]=guided?(chapters[chapter+1]||["results","Experiments"]):(route[i+1]||["results","Experiments"]);
  const back=guided?chapter>0:i>1;
  const bar=guided?`<div class="tourControls">
    <span class="tourStep">Demo · ${chapter+1} of ${chapters.length}</span>
    ${btn("pauseTour",ico("play")+"Resume demo","pauseTour")}
    <progress id="tourProgress" max="${tourLength}" value="${chapterStarts[chapter]}" aria-label="Tour progress"></progress>
    <span id="timeLeft">Paused</span>
  </div>`:page==="results"?"":btn("tour",ico("play")+"Watch demo · 60 s","quiet");
  $("foot").innerHTML=`<div class="footrow">
    ${btn("back",back?"Back":"Home","quiet")}${bar}
    ${btn("forward",page==="results"?ico("play")+"Watch again":"Next · "+label,"solid forward")}
  </div>`;
  $("back").onclick=()=>guided?openChapter(chapter-1):go(back?route[i-1][0]:"home");
  $("forward").onclick=()=>{
    if(guided)openChapter(chapter+1);
    else if(page==="results")startTour();
    else{if(next==="difference"){useLast=true;reading="fused_reader"}go(next,true)}
  };
  if($("tour"))$("tour").onclick=startTour;
  if(guided)$("pauseTour").onclick=()=>playing?pauseTour():resumeTour();
}
function screen(title,description,tag,html,tools="") {
  const items=sections[section][1];
  const tabs=items.map(([k,label])=>link(k,label,page===k?"sel":"")).join("");
  $("main").innerHTML=`<div class="screen">
    <nav class="sections" aria-label="${sections[section][0]} experiments">${tabs}</nav>
    <div class="lede"><div><h1>${title}</h1><p>${description}</p></div>${tools}</div>
    <div class="visual">${html}</div>
    <div class="provenance"><span>${tag}</span>${notes[page]?note(page):repository}</div></div>`;
  document.querySelector(".sections .sel").setAttribute("aria-current","step");
}
function results(){
  $("main").innerHTML=`<div class="screen directory">
    <div class="bar"><h1>All experiments</h1>${repository}</div>
    <div class="discover">
      ${btn("cacheStudy","<b>33.1%</b><span>less time per image with the revised cache on H20</span>")}
      ${link("activity","<b>3.81×</b><span>faster with replay on H20, from 223.37 to 58.66 ms</span>")}
      ${link("difference","<b>1 → 176</b><span>token differences in the Samoyed from step 8 to step 32</span>")}
    </div>
    <div class="topics">${sections.map(([heading,items])=>`<section><h2>${heading}</h2>
      ${items.map(([k,label])=>link(k,k==="nine"?"Race all nine":label)).join("")}</section>`).join("")}</div>
    </div>`;
  $("cacheStudy").onclick=showStudy;
}
function enableLive(){
  const button=$("quick");
  if(!button)return;
  button.innerHTML=ico("chip")+"Generate live";
  button.onclick=()=>{
    settings.cid=cidFor(subject);settings.seed=defaultSeed(settings.cid);
    runGPU(false);
  };
}
function home() {
  $("main").innerHTML=`<div class="hero">
    <div class="hero-art"><div class="portrait" data-class="${cidFor(subject)}">
      <img id="subjectPhoto" alt="${names[subject]}" src="${coverPhoto(subject)}">
      <div class="dissolve" aria-hidden="true">${range(256).map(i=>`<i style="--step:${plan.when[i]}"></i>`).join("")}</div>
      <div class="signature"><div id="artlabel"></div>${slider("portraitStep",1,20,20,"Preview illustration at generation step")}</div>
    </div></div>
    <div class="intro">
      <div class="eyebrow"><i></i>Autoregressive image generation</div>
      <h1>How much faster<br>can we draw <em>exactly<br>the same image?</em></h1>
      <p><a href="https://arxiv.org/abs/2507.01957" target="_blank" rel="noopener">Locality-aware Parallel Decoding (LPD)</a> draws distant patches together. <strong>We store them side by side</strong> so the GPU can write a whole group in one range.</p>
      <div class="choose"><span>Choose a subject</span><strong>${names[subject]}</strong></div>
      <div class="subjects" role="group" aria-label="Choose a subject">${featured.map(k=>`<button data-photo="${k}" title="${names[k]}" aria-pressed="${String(subject)===String(k)}" aria-label="${names[k]}"><img alt="" src="${coverPhoto(k)}"></button>`).join("")}</div>
      <div class="beginDemo">
      <div class="row start">
        ${btn("begin",ico("play")+"Watch the demo · 60 s","bright")}
        ${btn("quick","Race all nine","glass")}
      </div>
      <div class="captionDemo">The demo plays automatically. Watch the race, see how it works, then check what changed.</div>
      </div>
    </div></div>`;
  function reveal(v){
    let n=Math.round(v);
    text("artlabel",names[subject]+"  ·  Illustration  /  "+plan.offsets[n]+" of 256 patches");
    slide("portraitStep",n,`Step ${n} of 20`);
    all(".dissolve i").forEach((cell,i)=>cell.classList.toggle("revealed",plan.when[i]<=n));
  }
  function animate(){
    stop();
    if(reduced.matches){reveal(20);return}
    reveal(3);
    play(3,20,2100,reveal);
  }
  all("[data-photo]").forEach(el=>el.onclick=()=>selectSubject(el.dataset.photo));
  watch("portraitStep",v=>{stop();reveal(v)});
  $("begin").onclick=startTour;
  if($("quick"))$("quick").onclick=()=>{useRecording();go("nine",true)};
  if(backend)enableLive();
  animate();
}
function selectSubject(k) {
  subject=k;
  settings.cid=cidFor(k);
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
    "Each thumbnail shows the baseline’s output. Select a subject to replay the same input with three or nine methods. The clock follows the recorded GPU times.",
    "RTX PRO 6000 Blackwell Max-Q · 32 steps · One image per method",`
    <div class="recordGrid">${featured.map(k=>`<button data-pick="${k}">
      <img src="${preview(k)}" alt=""><span>${names[k]} <b>▶</b></span></button>`).join("")}</div>
    <div class="bar runFiles"><span>Have a recording of your own?</span>${btn("savedRuns","Open or save a run","secondary")}</div>`,
    segment("recordCount",[[3,"Three methods"],[9,"All nine"]],raceCount,"Methods to race"));
  bindSegment("recordCount",v=>{raceCount=+v});
  $("savedRuns").onclick=sourceDialog;
  all("[data-pick]").forEach(b=>b.onclick=()=>{
    subject=b.dataset.pick;
    settings.cid=cidFor(subject);settings.seed=defaultSeed(settings.cid);
    useRecording();go(raceCount===9?"nine":"race",true);
  });
}
function proof() {
  const list=featured.map(cidFor);
  const checks=list.map(id=>{
    const {rows}=recordings.get(id);
    const a=rows[0],b=rows.find(r=>r.id==="ranged_writes");
    return {matches:a.tokens[0].filter((token,p)=>token===b.tokens[0][p]).length,
      same:a.hashes[0]===b.hashes[0],src:a.images[0]};
  });
  const matched=checks.filter(c=>c.same&&c.matches===256).length;
  const first=cidFor(subject);
  let i=list.indexOf(first);
  screen("Did any pixels change?",
    "We changed how the model writes to memory, from indexed writes to range writes. With the same random draws, we compared every predicted token and every decoded pixel.",
    "Recorded · RTX PRO 6000 Blackwell Max-Q · 32 steps · One image per request",`
    <div class="split proofview">
      <div class="contact" role="group" aria-label="Select a generated image">
        ${list.map((k,j)=>`<button data-check="${j}" aria-label="${names[k]}"><img src="${checks[j].src}" alt=""></button>`).join("")}
      </div>
      <div class="explain">
        <h2>${matched} of ${list.length} pairs matched exactly.</h2>
        <div class="stats">${stat(number(sum(checks.map(c=>c.matches))),"matching token IDs") + stat(number(list.length*65536),"pixels checked")}</div>
        <div class="inspection">
          <button id="advanceImage" aria-label="Show next image"><img id="proofImg" alt=""></button>
          <div aria-live="polite">
            <small id="proofIndex"></small>
            <h3 id="proofName"></h3>
            <p><span id="pixelCheck"></span></p>
            ${btn("nextImage","Next image","quiet")}
          </div>
        </div>
        <p class="pairnote">A separate 20-step test gave the same result. All 16 image pairs matched across 1,048,576 pixels.</p>
      </div>
    </div>`);
  function choose(j) {
    i=(j+list.length)%list.length;
    $("proofImg").src=checks[i].src;
    text("pixelCheck",checks[i].matches+" of 256 tokens match. "+(checks[i].same?"All 65,536 pixels match.":"The decoded pixels differ."));
    $("proofImg").alt=names[list[i]];
    text("proofName",names[list[i]]);
    text("proofIndex","Image "+(i+1)+" of "+list.length);
    all("[data-check]").forEach((b,k)=>b.setAttribute("aria-pressed",String(k===i)));
  }
  all("[data-check]").forEach((b,j)=>b.onclick=()=>choose(j));
  $("nextImage").onclick=$("advanceImage").onclick=()=>choose(i+1);
  swipe($("proofImg"),d=>choose(i+d));
  choose(i<0?0:i);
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
    ranged_writes:"Write the same rows as one range.",
    hh_layout:"Group tokens by attention head for both writing and reading.",
    hn_layout:"Write by head, then copy into token order for reading.",
    ml_patch:"Combine writes and plan each step’s offsets on the CPU.",
    final_query_only:"Skip outputs the last layer never uses.",
    split_unified_fixed:"Process earlier patches and new positions separately in one kernel.",
    direct_reader:"Read temporary values where they were computed.",
    fused_reader:"Compute temporary values inside the kernel that reads them."
  };
  screen("How LPD draws an image",
    "Locality-aware Parallel Decoding (LPD) predicts distant patches together. Each patch gets a number called a token. Later groups use the earlier tokens as clues. A decoder turns the 256 tokens into pixels.",
    '<a class="repoLink" href="https://arxiv.org/abs/2507.01957" target="_blank" rel="noopener">Original LPD paper</a>',`
    <div class="primer">
      <div class="progression">
        ${[6,12,17,20].map(n=>`<div>${board("example"+n,"Illustration at step "+n)}<span>Step ${n}</span></div>`).join("")}
        <div class="idea"><strong>Our contribution</strong><p>LPD fixes the order in advance. We use it to plan memory writes and reuse GPU operations across images.</p></div>
      </div>
      <div class="glossary">${ids.map(id=>`<button data-explain="${id}"><strong>${methods[id][0]} ›</strong><span>${summary[id]}</span></button>`).join("")}</div>
    </div>`,link("nine","Compare times","secondary"));
  const data=record||fullRun(),layout=schedule(data.groups,data.order);
  const stages=[6,12,17,20];
  const checkpoints=stages.map(n=>Math.max(1,Math.round(n*layout.n/20)));
  const image=data.rows.find(r=>r.id==="baseline").images[data===record?sampleIndex:0];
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
  all("[data-explain]").forEach(b=>b.onclick=()=>{methodIndex=ids.indexOf(b.dataset.explain);go("nine")});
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
$("index").innerHTML=ico("grid")+"All experiments";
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
    if(b.dataset.go==="difference"){useLast=true;reading="fused_reader"}
    go(b.dataset.go,["race","nine","difference"].includes(b.dataset.go))
  }
  else pop("Measurement details",notes[b.dataset.note]());
});
function takeControl(e){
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
  if(e.key===" "&&!e.target.closest("button")){
    e.preventDefault();($("pauseTour")||$("play")||$("begin"))?.click();
  }
  if(e.key==="ArrowRight")($("forward")||$("begin"))?.click();
  if(e.key==="ArrowLeft")$("back")?.click();
});
document.addEventListener("fullscreenchange",labelFullScreen);
window.addEventListener("popstate",()=>go(location.hash.slice(1)));
// Preserve the full experiment on short projectors and split screens.
function fitWindow(){
  const w=document.documentElement.clientWidth,h=window.innerHeight;
  const stacked=w<=680 && h>=w;
  const scale=Math.min(1,w/(stacked?386:830),h/(stacked?784:650));
  const el=$("frame").style;
  el.setProperty("--frame-scale",scale);
  el.setProperty("--frame-height",h/scale+"px");
  el.setProperty("--frame-width",w/scale+"px");
}
window.addEventListener("resize",fitWindow);
fitWindow();
go(location.hash.slice(1)||"home");
checkBackend();
