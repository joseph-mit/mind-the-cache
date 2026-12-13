"use strict";

function throughput(){
  screen("One preview or a full queue?",
    "A batch is a group of images generated together. A larger batch can produce more samples per second, even if you wait longer for the first one.",
    "H20 · 32 steps · 5 warmups, 30 trials · Sampling only, before pixel decoding",`
    <div class="batchview">
      <div class="bar"><div id="mosaic"></div>${segment("batchMode",[[1,"1 image"],[64,"64 images"]],1,"Images per batch")}</div>
      <div class="through"><div class="batchline tablehead"><span>Method</span><span>Samples / s</span><span>Batch time</span><span>Speedup</span></div>
      <div id="rates"></div></div>
      <div id="batchNote"></div>
    </div>`,link("transfer","Why batch 24?","secondary"));
  function show(n){
    const v=STUDY.throughput, base=v.baseline[n].mean_ms;
    const order=ids.slice().sort((a,b)=>v[b][n].imgs_per_sec-v[a][n].imgs_per_sec);
    const best=v[order[0]][n], width=best.imgs_per_sec;
    $("mosaic").innerHTML=STUDY.grid.slice(0,n===1?1:8).map(([cid])=>`<img src="${photos[cid]}" alt="">`).join("");
    $("rates").innerHTML=order.map((id,i)=>{
      const a=v[id][n], rate=a.imgs_per_sec;
      return `<button data-working="${id}" class="batchline ${i===0?"champ":""}"><span>${methods[id][0]}</span>
      <span class="hbar"><i style="width:${rate/width*100}%"></i><b>${rate.toFixed(2)}</b></span><span>${a.mean_ms.toFixed(1)} ms</span><span>${(base/a.mean_ms).toFixed(2)}×</span></button>`;
    }).join("");
    all("[data-working]").forEach(b=>b.onclick=()=>{
      const id=b.dataset.working,a=v[id][n], projected=Math.floor(10000/a.mean_ms)*n;
      pop(methods[id][0],`<p>${methods[id][1]}</p><p>At ${n} per batch, sampling takes ${a.mean_ms.toFixed(2)} ms on average (standard deviation ${two(a.std_ms)} ms). At that pace, ${number(projected)} token grids would finish in ten seconds, counting only complete batches.</p><p>The decoder still needs to turn the grids into pixels.</p>`);
    });
    $("batchNote").innerHTML=result(`${methods[order[0]][0]} leads at batch ${n}.`,
     n===1?"The fused reader beats the baseline here. Try 64 to see how the ranking changes.":"Sampling 64 grids together raises the fastest rate to 120.75/s. That first batch takes 530 ms.");
  }
  bindSegment("batchMode",n=>show(+n));show(1);
}

function transfer(){
  let batch=24, model="LPD", device="H20";
  screen("Does the faster kernel stay faster?",
    "Two GPU programs read the same temporary data. One loads the values from memory. The other computes them as it goes. Which is faster depends on the GPU, the model and the batch size.",
    "20-step LPD and 18-block RandAR · Time per decoded image · Matched inputs within each pair",`
    <div class="comparison">
      <div class="bar filters">${segment("generator",[["LPD","LPD"],["RandAR","RandAR"]],model,"Generator")}
        ${segment("device",[["H20","H20"],["A100","A100"]],device,"GPU")}
        ${segment("batchPick",[[16,"Batch 16"],[24,"Batch 24"]],batch,"Batch size")}</div>
      <div class="split decision">
        <div class="explain"><p id="currentSetting"></p><div id="kernelRates"></div><div id="kernelDelta"></div></div>
        <div class="matrix" id="matrix"></div>
      </div>
      ${result("A third option wins at batch 24 on H20.","For 24 LPD images on H20, standard PyTorch attention was faster than either.")}
    </div>`,btn("fullSweep","All batch sizes","secondary"));
  const at=perImage;
  function draw(){
    const item=at(model,device,batch),{a,f,save}=item;
    text("currentSetting",`${model} on ${item.device} · ${batch} images together`);
    $("kernelRates").innerHTML=[["Direct",a],["Fused",f]].map(([label,time])=>`
      <div class="measure"><div class="bar"><strong>${label}</strong><b>${two(time)} ms</b></div>
      <div class="line"><i class="${time===Math.min(a,f)?"active":"past"}" style="width:${100*time/Math.max(a,f)}%"></i></div></div>`).join("");
    $("kernelDelta").innerHTML=`<h2 class="${save<0?"red":"blue"}">Fusion ${save>0?"saves":"costs"} ${pct(Math.abs(save))}</h2>`;
    $("matrix").innerHTML=`<div class="matrixhead"><span>Fusion vs. direct</span><span>16</span><span>24</span></div>`+
      [["LPD","H20"],["LPD","A100"],["RandAR","H20"],["RandAR","A100"]].map(([m,d])=>
        `<div><span>${m} · ${at(m,d,16).device}</span>${[16,24].map(b=>{
          const s=at(m,d,b).save;
          return `<button class="${s>0?"cool":"hot"}" aria-pressed="${m===model&&d===device&&b===batch}" data-case="${m},${d},${b}">${s>0?"−":"+"}${pct(Math.abs(s))}</button>`;
        }).join("")}</div>`).join("")+key([["past","Less time"],["diff","More time"]]);
    all("[data-case]").forEach(b=>b.onclick=()=>{
      const [m,d,n]=b.dataset.case.split(",");
      model=m;device=d;batch=+n;
      for(const [id,val] of [["generator",m],["device",d],["batchPick",n]])for(const b of $(id).children)b.setAttribute("aria-pressed",String(b.dataset.opt===val));
      draw();
    });
  }
  bindSegment("generator",v=>{model=v;draw()});bindSegment("device",v=>{device=v;draw()});bindSegment("batchPick",v=>{batch=+v;draw()});
  $("fullSweep").onclick=()=>pop("Where the ranking changes",`<p>These are the seven measured LPD batch sizes on H20. The two custom methods switch order between 16 and 24. The experiment does not identify an exact crossover between them.</p>
    <table><thead><tr><th>Batch</th><th>Direct</th><th>Fused</th><th>PyTorch</th></tr></thead><tbody>${Object.entries(STUDY.readers).map(([n,x])=>`<tr><th>${n}</th>${x.map(t=>`<td class="${t===Math.min(...x)?"blue":""}">${two(t)}</td>`).join("")}</tr>`).join("")}</tbody></table><p>Median milliseconds per image across seven blocks. Lower is faster.</p>`);
  draw();
}

function tile(){
  let batch=24,n=32;
  screen("What changes with one extra row?",
    "The GPU works on blocks of rows called tiles. We packed the temporary data into a smaller block. Try adding one row to see why that change can cost time.",
    "H20 · One synthetic layer · 192 earlier rows · 20 markers · 11 paired blocks per setting",`
    <div class="tilebox">
      <div class="bar">
        <div class="row"><strong>Rows</strong>${segment("rowChoice",[31,32,33,40].map(n=>[n,n]),n,"Active rows")}</div>
        <div class="row"><strong>Batch</strong>${segment("batchChoice",[16,24,32].map(n=>[n,n]),batch,"Batch size")}</div>
      </div>
      <div class="split">
        <div class="tilemap"><h3 id="tileTitle"></h3><div id="rowMap"></div>${key([["past","Context"],["active","Marker"],["empty","Padding"]])}</div>
        <div class="explain"><div id="tileSave"></div><div id="layer"></div></div>
      </div>
      <div id="tileNote"></div>
    </div>`);
  function draw(){
    const x=STUDY.tiles.find(a=>a.batch===batch && a.n===n);
    text("tileTitle",`${n} active rows in a ${x.height}-row tile`);
    $("rowMap").innerHTML=range(x.height).map(i=>`<i class="${i<n-20?"past":i<n?"active":"empty"}"></i>`).join("");
    $("tileSave").innerHTML=stat(Math.abs(x.gain).toFixed(1)+"%",x.gain>0?"less time with packing":"more time with packing",x.gain>0?"blue":"red");
    $("layer").innerHTML=`<div class="stats">${stat(x.median.current.toFixed(1)+" µs","Original")+stat(x.median.compact.toFixed(1)+" µs","Packed")}</div><p>Packing was faster in ${x.wins} of 11 paired trials.</p>`;
    $("tileNote").innerHTML=result(n<=32?"Try 33 rows.":"One extra row doubles the tile.",
      n<=32?"Up to 32 rows, both operations fit in one small tile. Row 33 forces attention to reserve space for 64.":"Packing keeps the projection at 32 rows. Attention still spans 64. With 33 or 40 rows, packing took longer in 65 of 66 trials across all three batch sizes.");
  }
  bindSegment("batchChoice",v=>{batch=+v;draw()});bindSegment("rowChoice",v=>{n=+v;draw()});draw();
}
function context(){
  const ranks=regrouped;
  let rank=range(256).find(i=>ranks[1].bounds(ranks[1].when[plan.order[i]]).prior-ranks[0].bounds(ranks[0].when[plan.order[i]]).prior===17)+1;
  if(!rank)rank=80;
  screen("What can this patch see?",
    "Keep the prediction order fixed and move the group boundaries. Patches in the same group cannot see each other’s content. Select any patch to compare its earlier neighbors.",
    "LPD · H20 · 20 groups · Equal attention counts · 50,000 paired images",`
    <div class="contextbox">
      <div class="twogrids">${ranks.map((_,i)=>`<div><h3>${i?"Large":"Small"} groups first</h3>
      ${board("context"+i,"Select a target to compare visible context",true)}<b id="prior${i}"></b></div>`).join("")}</div>
      ${key([["target","Target"],["active","Extra context"],["empty","Hidden"]])}
      <div class="transport"><b id="target"></b>${slider("targetRank",1,256,rank,"Prediction number")}<b id="gain"></b></div>
      ${result("213 of 256 predictions saw different context.","Exchanging 2.1% of links to earlier patches worsened the image quality score from 3.510 to 3.913 with no measurable time saving.")}
    </div>`,btn("score","Quality and timing","secondary"));
  function draw(r){
    rank=r;
    const p=plan.order[r-1];
    const priors=ranks.map(x=>x.bounds(x.when[p]).prior);
    slide("targetRank",rank);text("target","Patch "+r);
    text("gain",Math.abs(priors[1]-priors[0])+" links differ");
    priors.forEach((n,i)=>{
      text("prior"+i,n+" earlier patches");
      drawGrid("context"+i,photos.portrait,plan,0,{focus:p});
      const im=loadImage(photos.portrait);
      if(!im.naturalWidth)return;
      const ctx=$("context"+i).getContext("2d"),d=im.naturalWidth/16;
      for(let pos=0;pos<n;pos++){
        const loc=plan.order[pos],x=loc%16,y=loc>>4;
        ctx.drawImage(im,x*d,y*d,d,d,x*40,y*40,40,40);
        if(pos>=priors[1-i]){ctx.strokeStyle="#1693ff";ctx.lineWidth=5;ctx.strokeRect(x*40+3,y*40+3,34,34)}
      }
    });
  }
  $("score").onclick=()=>pop("Same work, different context",`<p>The two schedules allow 64,969 attention pairs each. Of the 30,738 links from predictions to earlier patches, 645 are replaced. That changes what 213 predictions can use.</p><p>Fréchet Inception Distance compares distributions of image features. Lower scores mean closer agreement with the reference data. The score increased by 0.403 (95% interval 0.328 to 0.476).</p><p>Time rose from 220.71 to 221.26 ms. The paired difference of 0.54 ms has a 95% interval from −0.51 to 1.15 ms. The tiger illustrates visibility under the two schedules.</p>`);
  for(const i of [0,1])pickCell($("context"+i),()=>plan.order[rank-1],p=>draw(plan.rank[p]));
  watch("targetRank",draw);currentDraw=()=>draw(rank);draw(rank);
}
function budget(){
  screen("How many steps fit a time limit?",
    "More steps let the model use more intermediate predictions. Adjust the time available for a preview and see which schedules fit, then compare their image quality.",
    "H20 · One image · Guidance 4.8 · 30 timing blocks · 50,000 images per quality estimate",`
    <div class="calculator">
      <div class="bar"><h2 id="deadline"></h2>${segment("policy",[["range_ms","Range writes"],["released","Released LPD"]],"range_ms","Writer")}</div>
      ${slider("limit",100,360,160,"Time limit in milliseconds")}
      <div class="budgetrows" id="budgets"></div>
      <div id="budgetResult"></div>
    </div>`);
  let n=160,policy="range_ms";
  function draw(){
    const rows=STUDY.sweep;
    slide("limit",n,n+" milliseconds");text("deadline",n+" ms");
    const pick=rows.filter(r=>r[policy]<=n).sort((a,b)=>a.reported_fid-b.reported_fid)[0];
    $("budgets").innerHTML=`<div><b>Steps</b><span>Time per image</span><b>FID ↓</b></div>`+rows.map(r=>`<div class="${r===pick?"champ":""}"><b>${r.steps}</b><div class="hbar"><i style="width:${r[policy]/3.6}%" class="${r[policy]>n?"late":""}"></i><u style="left:${n/3.6}%"></u><b>${r[policy].toFixed(1)} ms</b></div><b>${r.reported_fid.toFixed(3)}</b></div>`).join("");
    $("budgetResult").innerHTML=result(pick?`${pick.steps} steps give the lowest measured FID within budget.`:"No tested schedule fits.",
      "Fréchet Inception Distance (FID) compares image distributions. Lower is closer to the reference.");
  }
  watch("limit",v=>{n=v;draw()});bindSegment("policy",v=>{policy=v;draw()});draw();
}
function search(){
  screen("Can a search learn from failed edits?",
    "Two language models edited the same starting program. After each round, we gave them either no feedback, a list of failed checks, or the checks and a timing report.",
    "H20 · GPT-6 Astra and GPT-6.1 Sol · Five searches each · Two edits per round",`
    <div class="calculator">
      <div class="bar">${key([["active","Passed"],["slash","Failed checks"]])}${segment("modelPick",[["both","Both"],["astra","Astra"],["sol","Sol"]],"both","Search model")}</div>
      <div class="feedbackRows" id="feedbackRows"></div>
      ${result("More edits passed when the models saw which checks failed.","In rounds two and three, 38 of 40 edits passed with checks alone. Adding timing results raised that to 40 of 40, with no consistent further speedup.")}
    </div>`,btn("winner","What won?","secondary"));
  function draw(choice){
    $("feedbackRows").innerHTML=Object.entries(STUDY.rounds).map(([k,models],i)=>{
      const flags=(choice==="both"?[models.astra,models.sol]:[models[choice]]).flatMap(trials=>trials.flatMap(run=>run.slice(1).flat()));
      return `<article><div class="bar"><h3>${["No feedback","Validation checks","Checks and times"][i]}</h3><b>${flags.filter(Boolean).length} of ${flags.length} passed</b></div>
        <div class="flags">${flags.map(pass=>`<i class="${pass?"active":"slash"}"></i>`).join("")}</div></article>`;
    }).join("");
  }
  $("winner").onclick=()=>pop("The two edits that transferred",`<p>In the original three searches, all three winning programs combined adjacent writes and kept group sizes on the CPU. Compared with the best of eight handwritten choices, they saved 8.0% at 20 steps and 10.1% at 32 steps on new inputs, both at batch four.</p><p>The follow-up started from one winner. Across 30 searches, 22 selected another change. Of those, 21 replayed the image decoder. The marks show later edits in the two language model searches, grouped by model and repeat.</p>`);
  bindSegment("modelPick",draw);draw("both");
}
