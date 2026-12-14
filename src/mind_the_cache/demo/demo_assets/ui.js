"use strict";

const $ = id => document.getElementById(id);
const all = selector => [...document.querySelectorAll(selector)];
const text = (id,value) => {$(id).textContent=value};
const esc = value => String(value).replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const two = n => n.toFixed(2);
const number = n => Math.round(n).toLocaleString("en-US");
const ms = n => n>=10000 ? (n/1000).toFixed(2)+" s" : number(n)+" ms";
const pct = n => (100*n).toFixed(1)+"%";
const cap = name => name.charAt(0).toUpperCase()+name.slice(1);
const reduced = window.matchMedia("(prefers-reduced-motion: reduce)");
const artwork = new Map();
const paths = {
  play:'<path d="m7 4 12 8-12 8z" fill="currentColor"/>',
  pause:'<path d="M8 5v14M16 5v14" stroke-width="4"/>',
  again:'<path d="M3 10a9 9 0 1 1 2 8M3 4v6h6"/>',
  info:'<circle cx="12" cy="12" r="9"/><path d="M12 16v-5m0-3v-.15" stroke-width="2.5"/>',
  full:'<path d="M9 4H4v5m11-5h5v5M4 15v5h5m6 0h5v-5"/>',
  close:'<path d="M5 5l14 14M19 5 5 19"/>',
  chip:'<rect x="5" y="5" width="14" height="14" rx="2"/><path d="M9 2v3m6-3v3m-6 14v3m6-3v3M2 9h3m-3 6h3m14-6h3m-3 6h3"/><rect x="9" y="9" width="6" height="6"/>',
  stack:'<path d="m2 8 10-5 10 5-10 5zM2 12l10 5 10-5M2 16l10 5 10-5"/>',
  tune:'<path d="M3 7h4m4 0h10M3 17h11m4 0h3"/><circle cx="9" cy="7" r="2"/><circle cx="16" cy="17" r="2"/>',
  grid:'<path d="M3 3h7v7H3zM14 3h7v7h-7zM3 14h7v7H3zM14 14h7v7h-7z"/>',
  save:'<path d="M12 3v11m-4-4 4 4 4-4M4 15v5h16v-5"/>',
  check:'<path d="m4 12 5 5L20 6"/>'
};
const ico = key => `<svg aria-hidden="true" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">`+paths[key]+"</svg>";
const btn = (id,label,style="",attr="") => `<button type="button" id="${id}" class="${style}" ${attr}>${label}</button>`;
const link = (key,label,style="") => `<button type="button" data-go="${key}" class="${style}">${label}</button>`;
const note = (key,label="Measurement details") => `<button class="note" data-note="${key}">${ico("info")}${label}</button>`;
const options = (id,title,items,selected) => `<select id="${id}" aria-label="${esc(title)}">${items.map(([k,t])=>`<option value="${esc(k)}" ${String(k)===String(selected)?"selected":""}>${esc(t)}</option>`).join("")}</select>`;
const segment = (id,items,selected,title) => `<div class="switch" role="group" aria-label="${title}" id="${id}">${items.map(([k,t])=>`<button data-opt="${k}" aria-pressed="${String(k)===String(selected)}">${t}</button>`).join("")}</div>`;
function bindSegment(id,handler) {
  $(id).onclick=e=>{
    const b=e.target.closest("button");
    if (!b) return;
    for (const item of $(id).children) item.setAttribute("aria-pressed",String(b===item));
    handler(b.dataset.opt);
  };
}
const slider = (id,min,max,value,title,step=1) => `<input aria-label="${title}" type="range" id="${id}" min="${min}" max="${max}" step="${step}" value="${value}">`;
function slide(id,value,label) {
  const elem=$(id);
  elem.value=value;
  elem.style.setProperty("--progress",(100*(elem.valueAsNumber-Number(elem.min))/(Number(elem.max)-Number(elem.min)))+"%");
  if (label) elem.setAttribute("aria-valuetext",label);
}
const key = items => `<div class="legend">${items.map(([color,label])=>`<span><i class="${color}"></i>${label}</span>`).join("")}</div>`;
const result = (title,detail) => `<div class="finding"><strong>${title}</strong> <span>${detail}</span></div>`;
const stat = (val,desc,cls="") => `<div class="stat ${cls}"><strong>${val}</strong><span>${desc}</span></div>`;
const field = (name,control) => `<label class="field"><span>${name}</span>${control}</label>`;
const board = (id,title,click=false) => `<canvas id="${id}" width="640" height="640" ${click?'tabindex="0" role="grid"':'role="img"'} aria-label="${title}"></canvas>`;
const watch = (id,fn) => {$(id).oninput=e=>fn(+e.target.value)};

function pop(title,html,wide=false) {
  pauseTour();
  stop();
  text("modal-title",title);
  $("body").innerHTML=html;
  $("modal").classList.toggle("wide",wide);
  if (!$("modal").open) $("modal").showModal();
  $("body").scrollTop=0;
}
function closePop() {if($("modal").open){stopRequest();$("modal").close()}}
function loadImage(src) {
  if (!artwork.has(src)) {
    // Only allow the selected illustration or this batch item.
    if (src!==visualSource() && !record.rows.some(row=>row.images[sampleIndex]===src))
      throw Error("This image does not belong to the selected run.");
    const pic=new Image();
    const redraw=()=>{if(artwork.get(src)===pic)currentDraw?.()};
    pic.addEventListener("load",redraw,{once:true});
    pic.addEventListener("error",redraw,{once:true});
    pic.src=src;
    artwork.set(src,pic);
  }
  return artwork.get(src);
}
function paint(canvas,pic,draw) {
  if (!canvas) return;
  const update=()=>{
    if(canvas.isConnected)draw(canvas.getContext("2d"),pic);
  };
  if(pic.complete && pic.naturalWidth)update();
  else {
    const ctx=canvas.getContext("2d");
    ctx.clearRect(0,0,canvas.width,canvas.height);
    if(pic.complete){
      ctx.fillStyle="#425570";ctx.textAlign="center";
      ctx.font="bold "+canvas.width/18+"px system-ui";
      ctx.fillText("Image unavailable",canvas.width/2,canvas.height/2);
    }
  }
}
function pickCell(canvas,selected,fn) {
  canvas.onclick=e=>{
    const box=canvas.getBoundingClientRect();
    fn(clamp(Math.floor(16*(e.clientY-box.top)/box.height),0,15)*16+clamp(Math.floor(16*(e.clientX-box.left)/box.width),0,15));
  };
  canvas.onkeydown=e=>{
    const delta = {ArrowLeft:-1,ArrowRight:1,ArrowUp:-16,ArrowDown:16}[e.key];
    if(delta){e.preventDefault();e.stopPropagation();fn(clamp(selected()+delta,0,255))}
  };
}
function squareCrop(im) {
  const size=Math.min(im.naturalWidth,im.naturalHeight);
  const x=(im.naturalWidth-size)*(im.src===PORTRAITS[96] ? .9 : .5);
  return {x,y:(im.naturalHeight-size)/2,size};
}
function drawGrid(id,src,layout,step,{focus=-1,light=false,marks=[],fresh=false,dim=false}={}) {
  const canvas=$(id), pic=loadImage(src);
  paint(canvas,pic,(ctx,im)=>{
    const size=canvas.width/16;
    const crop=squareCrop(im);
    ctx.drawImage(im,crop.x,crop.y,crop.size,crop.size,0,0,canvas.width,canvas.height);
    const box=p=>[p%16*size,(p>>4)*size];
    for (let p=0;p<256;p++) {
      const [x,y]=box(p), s=layout.when[p];
      if(s>step) {
        ctx.fillStyle=light?"#e8eff9":"#e1eaf7";
        ctx.fillRect(x,y,size,size);
        ctx.fillStyle="#f8fbff";
        ctx.fillRect(x,y,size,2);ctx.fillRect(x,y,2,size);
      } else if (s===step && fresh) {
        ctx.fillStyle="#4e9fff44";ctx.fillRect(x,y,size,size);
        ctx.lineWidth=4;ctx.strokeStyle="#56baff";ctx.strokeRect(x+2,y+2,size-4,size-4);
      } else if(dim) {
        ctx.fillStyle="#ffffff42";ctx.fillRect(x,y,size,size);
      }
    }
    for (const p of marks) {
      const [x,y]=box(p);
      ctx.fillStyle="#ff524965";ctx.fillRect(x,y,size,size);
      ctx.strokeStyle="#ff4d48";ctx.lineWidth=3;ctx.strokeRect(x+2,y+2,size-4,size-4);
    }
    if(focus>=0) {
      const [x,y]=box(focus);
      ctx.strokeStyle="white";ctx.lineWidth=11;ctx.strokeRect(x+2,y+2,size-4,size-4);
      ctx.strokeStyle="#da353b";ctx.lineWidth=6;ctx.strokeRect(x+2,y+2,size-4,size-4);
    }
  });
}
function magnify(id,src,p) {
  paint($(id),loadImage(src),(ctx,im)=>{
    const crop=squareCrop(im),unit=crop.size/16;
    const x=clamp(p%16-1,0,13),y=clamp((p>>4)-1,0,13);
    ctx.drawImage(im,crop.x+x*unit,crop.y+y*unit,3*unit,3*unit,0,0,300,300);
    ctx.strokeStyle="#fff";ctx.lineWidth=8;ctx.strokeRect((p%16-x)*100,(Math.floor(p/16)-y)*100,100,100);
    ctx.strokeStyle="#ef4545";ctx.lineWidth=4;ctx.strokeRect((p%16-x)*100,(Math.floor(p/16)-y)*100,100,100);
  });
}

// One playback clock per page. Pausing or navigating cancels the pending frame.
let anim=0, onStop=null, currentDraw=null;
function stop() {
  cancelAnimationFrame(anim);
  if (onStop) onStop();
  anim=0; onStop=null;
  document.body.classList.remove("replaying");
}
function playbackValue(from,to,duration,ms) {
  return ms>=duration?to:from+(to-from)*clamp(ms/duration,0,1);
}
function play(from,to,duration,draw,finish,button) {
  stop();
  let origin=performance.now();
  let hiddenAt=document.hidden?origin:null;
  function visibility(){
    if(document.hidden)hiddenAt=performance.now();
    else if(hiddenAt!==null){origin+=performance.now()-hiddenAt;hiddenAt=null}
  }
  document.addEventListener("visibilitychange",visibility);
  document.body.classList.add("replaying");
  if(button) {
    button.innerHTML=ico("pause")+"Pause";
    onStop=()=>{button.innerHTML=ico("play")+"Play"};
  }
  const restore=onStop;
  onStop=()=>{document.removeEventListener("visibilitychange",visibility);restore?.()};
  function tick(now) {
    if(document.hidden){anim=requestAnimationFrame(tick);return}
    const value=playbackValue(from,to,duration,now-origin);
    draw(value);
    if(value!==to)anim=requestAnimationFrame(tick);
    else {stop();if(finish)finish()}
  }
  anim=requestAnimationFrame(tick);
}
function timeline(title,max,initial,render,{rate=240,first=1}={}) {
  let n=initial;
  function seek(v) {
    n=Math.round(v);
    slide("timeline",n,`${title} ${n} of ${max}`);
    text("position",`${title} ${n} / ${max}`);
    render(n);
  }
  currentDraw=()=>seek(n);
  $("play").onclick=()=>{
    if(anim){stop();return}
    if(n===max)n=first;
    play(n,max,Math.max(280,(max-n)*rate),seek,()=>{
      $("play").innerHTML=ico("again")+"Replay";
    },$("play"));
  };
  watch("timeline",v=>{stop();seek(v);$("play").innerHTML=ico("play")+"Play"});
  seek(n);
  return v=>{stop();seek(v)};
}
const player = (n,first=1,label="Generation step") => `<div class="transport">${btn("play",ico("play")+"Play","solid")}${slider("timeline",first,n,first,label)}<b id="position"></b></div>`;
