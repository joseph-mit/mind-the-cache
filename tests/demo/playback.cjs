// Exercise the browser's calculations without a browser or GPU.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const dir = process.argv[2];
const context = vm.createContext({assert});
function load(file) {
  vm.runInContext(fs.readFileSync(path.join(dir, file), "utf8"), context, {filename:file});
}
load("study.js");
load("model.js");
fs.readdirSync(dir).filter(f=>f.startsWith("run-")).forEach(load);

function check() {
  assert.equal(recordings.size, 6);
  for(const data of recordings.values()) {
    const layout = validateRun(data);
    for(const row of data.rows) {
      row.marks.forEach((t,i)=>{
        const [lo,hi] = progressAt(row, layout, t, "legacy");
        assert.equal(hi,i+1);
        assert.equal(lo,row.id==="ml_patch"?i+1:i);
        assert.deepEqual(progressAt(row,layout,t,data.boundary),[i+1,i+1]);
      });
      assert.equal(progressAt(row,layout,row.total,"legacy")[0],layout.n);
    }
    for(let n=1;n<=layout.n;n++) {
      const b=layout.bounds(n);
      assert.equal(b.mark,b.prior+1);
      assert.equal(b.end-b.mark,layout.groups[n-1]);
      assert.equal(b.added,n===1?1:layout.groups[n-2]);
    }
  }
  const firstChanges = [[292,11,144],[258,15,70],[88,14,145],[96,25,29],[33,10,115],[437,25,34]];
  for(const [cid,step,total] of firstChanges) {
    const data=recordings.get(cid);
    const comparison=compareIDs(data.rows[0].tokens[0],data.rows[8].tokens[0],schedule(data.groups,data.order));
    assert.equal(earliest(comparison.counts),step);
    assert.equal(comparison.counts[step-1],1);
    assert.equal(comparison.counts.at(-1),total);
  }
  const data=recordings.get(258);
  const fastest=n=>profile(n).sort((a,b)=>a.total-b.total)[0].name;
  assert.equal(fastest(1),"Eager");
  assert.equal(fastest(3),"Prepared");
  assert.equal(fastest(4),"Prepared");
  assert.equal(fastest(5),"Prepared");
  assert.equal(fastest(6),"Step replay");
  assert.equal(fastest(8),"Step replay");
  assert.equal(perImage("RandAR","H20",24).f.toFixed(2),"49.81");
  assert.equal(perImage("RandAR","A100",24).f.toFixed(2),"62.74");
  assert.ok(perImage("LPD","H20",16).save>0);
  assert.ok(perImage("LPD","H20",24).save<0);
  assert.ok(perImage("LPD","A100",24).save>0);
  assert.throws(()=>validateRun({...data,order:Array(256).fill(0)}));
  assert.throws(()=>validateRun({...data,rows:[data.rows[0],data.rows[0]]}));
  const broken=JSON.parse(JSON.stringify(data));
  broken.rows[0].marks[2]=0;
  assert.throws(()=>validateRun(broken));
}
vm.runInContext("("+check.toString()+")()",context);

