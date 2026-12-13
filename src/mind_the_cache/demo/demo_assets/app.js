"use strict";

const sections=[
  ["Generate", [["home","Subjects"],["race","Race"],["proof","Image pairs"]]],
  ["Understand",[["cache","Cache writes"],["activity","GPU activity"],["payback","Setup cost"]]],
  ["Compare",[["nine","All nine"],["difference","First difference"],["pairs","Close-up"],["throughput","Batches"]]],
  ["Explore",[["transfer","GPU choice"],["tile","Tile size"],["context","Context"],["budget","Time limit"],["search","Search"]]]
];
const route = sections.flatMap(x=>x[1]);
const pages={home, race, proof, cache, activity, payback, nine, difference, pairs, throughput, transfer, tile, context, budget, search};
const tour=["home","race","cache","activity","payback","difference","transfer","tile","context"];
const shortcuts={home:"Race",race:"See how it works",cache:"See the GPU trace",activity:"Include setup",payback:"Compare tokens",
  difference:"Change the GPU",transfer:"Change one row",tile:"Regroup patches",context:"Back to start"};
const names = {portrait:"Tiger", ...Object.fromEntries(STUDY.grid)};
names[437]="Lighthouse";
const featured=["portrait",88,437,96,33,258];
const cidFor = p=>p==="portrait"?292:Number(p);
let subject="portrait", page="home", section=0, journey=false;
let goAuto=false, routeStamp=0;
function go(next,auto=false) {
  if (!Object.hasOwn(pages,next)) next="home";
  if ($("modal").open) closePop();
  stop(); currentDraw=null; goAuto=auto; routeStamp++;
  page=next;
  section=sections.findIndex(s=>s[1].some(([k])=>k===page));
  $("nav").innerHTML=sections.map(([title,group],i)=>
    link(group[0][0],title,i===section?"active":"")).join("");
  $("nav").children[section].setAttribute("aria-current","page");
  $("main").className=page;
  document.body.className=page==="home"?"cover":"";
  if(location.hash!=="#"+next) {
    try{history.pushState(null,"","#"+next)}catch{location.hash=next}
  }
  showSource();
  pages[page]();
  const index=route.findIndex(([k])=>k===page);
  const nextPage=route[(index+1)%route.length];
  let idx=tour.indexOf(page);
  if(idx<0) journey=false;
  const guided=journey&&idx>=0;
  const nextKey=guided?tour[(idx+1)%tour.length]:nextPage[0];
  const label=guided?shortcuts[page]:"Next · "+nextPage[1];
  $("foot").innerHTML=page==="home"?
    `<div class="highlights">
       ${btn("cacheStudy","<b>33.1%</b><span>less time with a revised cache</span>")}
       ${link("activity","<b>3.81×</b><span>faster with step replay</span>")}
       ${link("difference","<b>1 to 91</b><span>changed tokens in one run</span>")}
     </div>`:
    `<div class="footrow">${guided?btn("endtour","Exit tour","quiet"):btn("tour","Guided tour","quiet")}
       <div class="dots">${(guided?tour:route.map(r=>r[0])).map((k,i)=>`<button aria-label="Go to ${route.find(r=>r[0]===k)[1]}" title="${route.find(r=>r[0]===k)[1]}" data-go="${k}" class="${k===page?"now":i<(guided?idx:index)?"done":""}"></button>`).join("")}</div>
       ${btn("forward",label,"next")}</div>`;
  if($("cacheStudy"))$("cacheStudy").onclick=()=>{journey=false;showStudy()};
  if($("forward"))$("forward").onclick=()=>{if(nextKey==="home")journey=false;if(nextKey==="difference"&&guided){useLast=false;reading="fused_reader"}go(nextKey,true)};
  if($("endtour"))$("endtour").onclick=()=>{journey=false;go(page)};
  if($("tour"))$("tour").onclick=()=>{journey=true;begin()};
  window.scrollTo(0,0);
  $("main").focus({preventScroll:true});
}
function screen(title,description,tag,html,tools="") {
  $("main").innerHTML=`<div class="screen">
    <nav class="sections" aria-label="${sections[section][0]} experiments">${sections[section][1].map(([k,label])=>link(k,label,page===k?"sel":"")).join("")}</nav>
    <div class="lede"><div><h1>${title}</h1><p>${description}</p></div>${tools}</div>
    <div class="visual">${html}</div>
    <div class="provenance"><span>${tag}</span>${note(page)}</div></div>`;
}
function home() {
  const live=sourceMode==="live";
  $("main").innerHTML=`<div class="hero">
    <div class="hero-art"><div class="portrait">
      <img id="subjectPhoto" alt="${names[subject]}" src="${photos[subject]}">
      <div class="dissolve" aria-hidden="true">${range(256).map(i=>`<i style="--step:${plan.when[i]}"></i>`).join("")}</div>
      <div class="signature"><div id="artlabel"></div>${slider("portraitStep",1,20,20,"Preview illustration at generation step")}</div>
    </div></div>
    <div class="intro">
      <div class="eyebrow"><i></i>Autoregressive image generation</div>
      <h1>How much faster<br>can we draw <em>exactly<br>the same image?</em></h1>
      <p>The model draws a few patches at a time. Each group helps it predict the next. We changed how the GPU stores those clues to shorten the wait for an image.</p>
      <div class="subjects" aria-label="Select an image">${featured.map(k=>`<button data-photo="${k}" title="${names[k]}" aria-pressed="${String(subject)===String(k)}" aria-label="${names[k]}"><img alt="" src="${photos[k]}"></button>`).join("")}</div>
      <div class="row start">${btn("begin",ico("play")+(live?"Generate":"Play comparison"),"bright")}
      ${btn("choices",live?ico("tune")+"Settings":ico("grid")+"See recordings","glass")}</div>
      <div class="extras">${btn("tour","90-second tour","underline")}<span>·</span>${btn("pickMode",live?"Use recordings":service==="gpu"?"Live GPU & recordings":"Open a saved run","underline")}</div>
    </div></div>`;
  function reveal(v){
    let n=Math.round(v);
    text("artlabel",names[subject]+"  ·  Illustration  /  "+plan.offsets[n]+" of 256 patches");
    slide("portraitStep",n,`Step ${n} of 20`);
    all(".dissolve i").forEach((cell,i)=>cell.classList.toggle("revealed",plan.when[i]<=n));
  }
  function animate(){
    stop();reveal(20);
    if(!reduced.matches) play(14,20,1750,reveal);
  }
  all("[data-photo]").forEach(el=>el.onclick=()=>selectSubject(el.dataset.photo));
  watch("portraitStep",v=>{stop();reveal(v)});
  $("begin").onclick=()=>{journey=false;begin()};
  $("pickMode").onclick=sourceDialog;
  $("choices").onclick=live?()=>openSettings(false):gallery;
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
  pop("Choose a recording",`<p>Each subject has nine recorded runs. Choose one to compare three ways of drawing exactly the same image.</p>
    <div class="gallery">${featured.map(k=>`<button data-pick="${k}"><img src="${recordings.get(cidFor(k)).rows[0].images[0]}" alt="">${names[k]}</button>`).join("")}</div>
    <p>${link("proof","See all 16 paired images","quiet")}</p>`,true);
  all("[data-pick]").forEach(b=>b.onclick=()=>{
    const target=page;
    sourceMode="recorded";
    selectSubject(b.dataset.pick);
    if(target==="race"||target==="nine")go(target,true);
  });
}
function begin(){
  if(sourceMode==="live")runGPU(false);
  else {if(sourceMode==="recorded")useRecording();go("race",true)}
}
function proof() {
  const list=STUDY.grid.map(([k])=>k);
  let i=Math.max(0,list.indexOf(cidFor(subject)));
  screen("Did any pixels change?","We changed how the model writes to memory. For each pair we kept the class, prediction order and random seed fixed, then checked every token and every pixel.",
    "LPD · 20 steps · Two batches of 8 · Guidance 4.8",`
    <div class="split proofview">
      <div class="picture"><img id="proofImg" alt=""><span class="tag" id="proofName"></span></div>
      <div class="explain">
        <div class="contact">${list.map((k,j)=>`<button data-check="${j}" aria-label="${names[k]}"><img src="${photos[k]}" alt=""></button>`).join("")}</div>
        <div class="stats">${stat("4,096","matching token IDs") + stat("1,048,576","matching RGB pixels")}</div>
        ${result("All 16 images matched exactly.","Each preview stands for two identical images. We checked the original pixels before compressing the previews.")}
      </div>
    </div>`);
  function choose(j) {
    i=(j+list.length)%list.length;
    $("proofImg").src=photos[list[i]];
    $("proofImg").alt=names[list[i]];
    text("proofName",names[list[i]]+" · "+(i+1)+" / 16");
    all("[data-check]").forEach((b,k)=>b.setAttribute("aria-pressed",String(k===i)));
  }
  all("[data-check]").forEach((b,j)=>b.onclick=()=>choose(j));
  $("proofImg").onclick=()=>choose(i+1);
  swipe($("proofImg"),d=>choose(i+d));
  choose(i);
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
  pop("How the model draws",`<p>A token is a number that represents a patch of an image. The model predicts 256 of them, then a decoder turns the 16 × 16 grid into a 256 × 256 image.</p>
    <p>In autoregressive generation, each prediction uses earlier predictions. Locality-aware Parallel Decoding (LPD) groups distant patches so it can predict several at once while keeping nearby clues available for later steps.</p>
    <p>Our experiments ask how to preserve those clues and spend less time moving data and launching GPU operations. The model weights stay fixed.</p>
    <p>Use the controls or press <kbd>←</kbd> <kbd>→</kbd> to change views, <kbd>Space</kbd> to play or pause and <kbd>F</kbd> for fullscreen.</p>
    <div class="row">${link("cache","Explore the cache","solid")}${link("activity","See the 3.81× result","quiet")}</div>`);
}
function fullscreen(){
  if(document.fullscreenElement)document.exitFullscreen();
  else if(document.documentElement.requestFullscreen)document.documentElement.requestFullscreen().catch(()=>pop("Fullscreen", "<p>Use the fullscreen command in your browser’s View menu.</p>"));
  else pop("Fullscreen", "<p>Use the fullscreen command in your browser’s View menu.</p>");
}
$("full").onclick=fullscreen;
$("full").innerHTML=ico("full");
$("help").onclick=about;
$("help").innerHTML=ico("info");
$("source").onclick=sourceDialog;
$("dismiss").onclick=closePop;
$("dismiss").innerHTML=ico("close");
$("modal").addEventListener("click",e=>{if(e.target===$("modal"))closePop()});
document.addEventListener("click",e=>{
  const b=e.target.closest("[data-go],[data-note]");
  if(!b)return;
  if(b.dataset.go){
    if(b.dataset.go==="difference" && (page==="home"||page==="nine")){useLast=false;reading="fused_reader"}
    journey=false;go(b.dataset.go)
  }
  else pop("Measurement details",notes[b.dataset.note]());
});
document.addEventListener("visibilitychange",()=>{if(document.hidden)stop()});
document.addEventListener("keydown",e=>{
  if(e.altKey||e.ctrlKey||e.metaKey||$("modal").open||e.target.closest("input,select,textarea,canvas"))return;
  if(e.key==="f"||e.key==="F")fullscreen();
  if(e.key===" "&&!e.target.closest("button")){e.preventDefault();($("play")||$("begin"))?.click()}
  if(e.key==="ArrowRight")$("forward")?.click()??null;
  if(e.key==="ArrowLeft")go(route[(route.findIndex(([k])=>k===page)+route.length-1)%route.length][0]);
});
document.addEventListener("fullscreenchange",()=>{
  const label=document.fullscreenElement?"Exit fullscreen":"Enter fullscreen";
  $("full").setAttribute("aria-label",label);$("full").title=label;
});
window.addEventListener("popstate",()=>{journey=false;go(location.hash.slice(1))});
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
