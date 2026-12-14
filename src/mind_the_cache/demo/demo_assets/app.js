"use strict";

const sections=[
  ["Generate", [["home","Subjects"],["race","Three-way race"],["proof","Image pairs"]]],
  ["Understand",[["nine","All nine"],["cache","Cache writes"],["activity","GPU activity"],["payback","Setup cost"]]],
  ["Compare",[["difference","First difference"],["pairs","Close-up"],["throughput","Batches"]]],
  ["Explore",[["transfer","GPU choice"],["tile","Tile size"],["context","Context"],["budget","Time limit"],["search","Search"]]]
];
const route=sections.flatMap(([,items])=>items);
const pages={home, race, proof, cache, activity, payback, nine, difference, pairs, throughput, transfer, tile, context, budget, search, results};
const subjects={portrait:"Tiger", ...Object.fromEntries(STUDY.grid)};
const names={...subjects,437:"Lighthouse",33:"Sea turtle"};
const featured=["portrait",258,88,96,33,437];
const preview=k=>recordings.get(cidFor(k)).rows[0].images[0];
const coverPhoto=k=>k==="portrait"?photos.portrait:PORTRAITS[k]??preview(k);
const cidFor=k=>k==="portrait"?292:Number(k);
let subject="portrait", page="home", section=0, goAuto=false;

// Each chapter controls the same charts and recorded samples as its interactive view.
const chapters=[
  ["race","Race"],["nine","All nine"],["cache","Cache"],["activity","GPU time"],["payback","Setup"],["difference","Tokens"]
];
const chapterLength=10;
let chapter=-1, chapterFrame=null, tourClock=0, elapsed=0, playing=false;
function pauseTour(){
  playing=false;
  cancelAnimationFrame(tourClock);
  document.body.classList.remove("touring");
  if($("pauseTour"))$("pauseTour").innerHTML=ico("play")+"Resume tour";
}
function resumeTour(){
  if(chapter<0 || !chapterFrame || playing)return;
  stop();
  playing=true;
  document.body.classList.add("touring");
  $("pauseTour").innerHTML=ico("pause")+"Pause tour";
  const start=performance.now()-elapsed*1000;
  let lastSecond=-1;
  function tick(now){
    if(!playing)return;
    elapsed=clamp((now-start)/1000,0,chapterLength);
    if(elapsed>=chapterLength){openChapter(chapter+1);return}
    const second=Math.floor(elapsed);
    if(second!==lastSecond){
      const left=chapterLength*(chapters.length-chapter)-second;
      text("timeLeft",left+" s left");
      lastSecond=second;
    }
    $("tourProgress").value=chapter*chapterLength+elapsed;
    chapterFrame(elapsed);
    tourClock=requestAnimationFrame(tick);
  }
  tick(performance.now());
}
function openChapter(index,paused=false){
  if(index<0){go("home");return}
  if(index>=chapters.length){go("results");return}
  if(!record || sourceMode!=="recorded")useRecording();
  if(index===0)compareID=null;
  if(chapters[index][0]==="difference"){useLast=false;reading="fused_reader"}
  go(chapters[index][0],false,index);
  if(paused)chapterFrame(chapterLength);
  else resumeTour();
}
function startTour(){
  explicitChoice=true;
  useRecording();
  openChapter(0);
}
function go(next,auto=false,index=-1) {
  if(!Object.hasOwn(pages,next))next="home";
  const continuing=chapter>=0 && (index>=0 || next==="results");
  pauseTour();
  if($("modal").open)closePop();
  stop();
  currentDraw=null;chapterFrame=null;chapter=index;elapsed=0;
  goAuto=auto;
  page=next;
  section=sections.findIndex(([,items])=>items.some(([k])=>k===page));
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
    ${btn("cacheStudy","<b>33.1%</b><span>less time per image on H20</span>")}
    ${link("activity","<b>3.81×</b><span>faster with replay on H20</span>")}
    ${link("difference","<b>1 → 176</b><span>token differences in one Samoyed</span>")}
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
  const [next,label]=guided?(chapters[chapter+1]||["results","Results"]):(route[i+1]||["results","Results"]);
  const back=guided?chapter>0:i>1;
  const bar=guided?`<div class="tourControls">
    ${btn("pauseTour",ico("play")+"Resume tour","pauseTour")}
    <progress id="tourProgress" max="${chapterLength*chapters.length}" value="${chapterLength*chapter}" aria-label="Tour progress"></progress>
    <span id="timeLeft">${chapterLength*(chapters.length-chapter)} s left</span>
  </div>`:page==="results"?"":btn("tour",ico("play")+"Play tour","quiet");
  $("foot").innerHTML=`<div class="footrow">
    ${btn("back",back?"Back":"Home","quiet")}${bar}
    ${btn("forward",page==="results"?ico("play")+"Replay tour":"Next · "+label,"solid forward")}
  </div>`;
  $("back").onclick=()=>guided?openChapter(chapter-1,!playing):go(back?route[i-1][0]:"home");
  $("forward").onclick=()=>{
    if(guided)openChapter(chapter+1,!playing);
    else if(page==="results")startTour();
    else{if(next==="difference"){useLast=false;reading="fused_reader"}go(next,true)}
  };
  if($("tour"))$("tour").onclick=startTour;
  if(guided)$("pauseTour").onclick=()=>playing?pauseTour():resumeTour();
}
function screen(title,description,tag,html,tools="") {
  const guided=chapter>=0;
  const items=guided?chapters:sections[section][1];
  const tabs=items.map(([k,label],i)=>guided?
    `<button data-chapter="${i}" class="${k===page?"sel":""}"><span>${i+1}</span>${label}</button>`:
    link(k,label,page===k?"sel":"")).join("");
  $("main").innerHTML=`<div class="screen">
    <nav class="sections${guided?" chapters":""}" aria-label="${guided?"Guided tour":sections[section][0]} experiments">${tabs}</nav>
    <div class="lede"><div><h1>${title}</h1><p>${description}</p></div>${tools}</div>
    <div class="visual">${html}</div>
    <div class="provenance"><span>${tag}</span>${note(page)}</div></div>`;
  document.querySelector(".sections .sel").setAttribute("aria-current","step");
  for(const b of all("[data-chapter]"))b.onclick=()=>openChapter(+b.dataset.chapter,!playing);
}
function results(){
  const labels={
    home:"Choose a subject",race:"Race three versions",proof:"Compare image pairs",
    cache:"Follow one patch",activity:"Watch GPU activity",payback:"Include setup time",
    nine:"Race all nine",difference:"Find the first change",pairs:"Magnify two images",throughput:"Try 64 images at once",
    transfer:"Switch GPUs",tile:"Add one row",context:"Change patch groups",budget:"Set a time limit",search:"Compare searches"
  };
  $("main").innerHTML=`<div class="screen directory">
    <h1>All experiments</h1>
    <div class="discover">
      ${btn("cacheStudy","<b>33.1%</b><span>less time per image with the revised cache on H20</span>")}
      ${link("activity","<b>3.81×</b><span>faster on H20 after setup, from 223.37 to 58.66 ms</span>")}
      ${link("difference","<b>1 → 176</b><span>token differences in the Samoyed from step 8 to step 32</span>")}
    </div>
    <div class="topics">${sections.map(([heading,items])=>`<section><h2>${heading}</h2>
      ${items.map(([k])=>link(k,labels[k])).join("")}</section>`).join("")}</div>
    </div>`;
  $("cacheStudy").onclick=showStudy;
}
function enableLive(){
  const button=$("quick");
  if(!button)return;
  button.innerHTML=ico("chip")+"Generate live";
  button.onclick=()=>{
    settings.cid=cidFor(subject);settings.seed=defaultSeed(settings.cid);
    sourceMode="live";explicitChoice=true;runGPU(false);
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
      <p><a href="https://arxiv.org/abs/2507.01957" target="_blank" rel="noopener">Locality-aware Parallel Decoding (LPD)</a> draws distant patches together. <strong>Our insight</strong> was that patches far apart in the image can sit side by side in memory. The GPU can write them in one range.</p>
      <div class="choose"><span>Choose a subject</span><strong>${names[subject]}</strong></div>
      <div class="subjects" role="group" aria-label="Choose a subject">${featured.map(k=>`<button data-photo="${k}" title="${names[k]}" aria-pressed="${String(subject)===String(k)}" aria-label="${names[k]}"><img alt="" src="${coverPhoto(k)}"></button>`).join("")}</div>
      <div class="row start">
        ${btn("begin",ico("play")+"Play 60-second tour","bright")}
        ${btn("quick","Race all nine","glass")}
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
  explicitChoice=true;
  subject=k;
  settings.cid=cidFor(k);
  settings.seed=defaultSeed(settings.cid);
  sourceMode=sourceMode==="import"?"recorded":sourceMode;
  if(sourceMode==="recorded")useRecording();else record=null;
  go("home");
}
function gallery() {
  const nineWay=page==="nine";
  pop("Recorded races",`<p>Choose a subject to play ${nineWay?"all nine methods":"the three-way race"}. These are the actual GPU outputs. The cover illustrates how patches appear.</p>
    <div class="gallery">${featured.map(k=>`<button data-pick="${k}"><img src="${recordings.get(cidFor(k)).rows[0].images[0]}" alt="">${names[k]}</button>`).join("")}</div>
    <div class="row">${link("proof","Check pixel matches","quiet")}${btn("savedRuns","Open or save a run","quiet")}</div>`,true);
  $("savedRuns").onclick=sourceDialog;
  all("[data-pick]").forEach(b=>b.onclick=()=>{
    subject=b.dataset.pick;explicitChoice=true;
    settings.cid=cidFor(subject);settings.seed=defaultSeed(settings.cid);
    useRecording();go(nineWay?"nine":"race",true);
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
    "We switched from indexed writes to range writes. For each image we kept the random draws fixed, then checked every predicted token and every decoded pixel.",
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

function about(){
  pop("How it works",`<p>A token is a number that represents a patch of an image. The model predicts 256 of them, then a decoder turns the 16 × 16 grid into a 256 × 256 image.</p>
    <p>In autoregressive generation, each prediction uses earlier predictions. <a href="https://arxiv.org/abs/2507.01957" target="_blank" rel="noopener">Zhang et al. introduced Locality-aware Parallel Decoding (LPD)</a>, which groups distant patches so it can predict several at once and use them as clues for nearby patches later.</p>
    <p><strong>Our contribution.</strong> We use the order of prediction to plan cache writes, specialize attention and replay GPU operations. The same trained model can run faster. We compare both the sampled tokens and the final pixels to see which changes preserve the image.</p>
    <p>The tour advances on its own. Select a patch or adjust a control to pause it. Resume tour picks up the guided playback. Use <kbd>Space</kbd> to play or pause, <kbd>←</kbd> <kbd>→</kbd> to change views and <kbd>F</kbd> for full screen.</p>
    <div class="row">${link("cache","Explore the cache","solid")}${link("activity","See the 3.81× result","quiet")}</div>`);
}
function fullscreen(){
  if(document.fullscreenElement)document.exitFullscreen();
  else if(document.documentElement.requestFullscreen)document.documentElement.requestFullscreen().catch(()=>pop("Full screen", "<p>Use the fullscreen command in your browser’s View menu.</p>"));
  else pop("Full screen", "<p>Use the fullscreen command in your browser’s View menu.</p>");
}
function labelFullScreen(){
  const name=document.fullscreenElement?"Exit full screen":"Full screen";
  $("full").innerHTML=ico("full")+name;
  $("full").title=name+" (F)";
}
labelFullScreen();
$("full").onclick=fullscreen;
$("help").onclick=about;
$("help").innerHTML=ico("info")+"How it works";
$("source").onclick=gallery;
$("source").innerHTML=ico("stack")+"Recordings";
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
    if(b.dataset.go==="difference"){useLast=false;reading="fused_reader"}
    go(b.dataset.go,b.dataset.go==="race"||b.dataset.go==="nine")
  }
  else pop("Measurement details",notes[b.dataset.note]());
});
function takeControl(e){
  if(playing && e.isTrusted && e.target.closest("main button:not([data-chapter]), main canvas, main input, main select, [data-slot]"))pauseTour();
}
for(const event of ["pointerdown","click","input","keydown"])document.addEventListener(event,takeControl,true);
document.addEventListener("visibilitychange",()=>{if(document.hidden){pauseTour();stop()}});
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
