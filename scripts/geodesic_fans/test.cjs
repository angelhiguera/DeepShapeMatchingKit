'use strict';
const assert = require('node:assert/strict');
const fs = require('node:fs');
const {prepare, fan, fromBase64, runs, arrivals, regionName} = require('./geometry.js');

const close = (x,y) => assert.ok(Math.abs(x-y)<1e-8, x+' != '+y);
function checkVector(a,b) { a.forEach((v,k)=>close(v,b[k])); }
function distance(a,b) { return Math.hypot(...a.map((v,k)=>v-b[k])); }

// Fold a triangulated square 90 degrees about x=1 without stretching it.
const fold = ([x,y,z]) => x>1 ? [1,y,1-x] : [x,y,z];
const rigid = ([x,y,z]) => [z-3,x+4,y-8];
const v=[], faces=[];
for(let j=0;j<5;j++) for(let i=0;i<5;i++) {
  const k=v.length;
  v.push([i-2,j-2,0]);
  if(i<4 && j<4) faces.push([k,k+1,k+6],[k,k+6,k+5]);
}
const labels=v.map(([x])=>x>0 ? 2 : -1);
const plane=prepare(v,faces,labels);
const bent=prepare(v.map(fold),faces,labels);
const moved=prepare(v.map(fold).map(rigid),faces,labels);
const run=m=>fan(m,12,16,12,1.8);
const flatRays=run(plane), bentRays=run(bent), rigidRays=run(moved);
let beyondFold=0;
for(const [k,r] of flatRays.entries()) {
  assert.equal(r.status,'limit');
  assert.equal(r.samples.length,12);
  for(const [j,s] of r.samples.entries()) {
    close(s.s,(j+1)*1.8/12);
    checkVector(s.omega,[s.s,0,0]);
    const q=bentRays[k].samples[j], a=rigidRays[k].samples[j];
    checkVector(q.pos,fold(s.pos));
    checkVector(a.pos,rigid(q.pos));
    checkVector(q.omega,a.omega);
    assert.equal(q.label,s.label);
    assert.equal(a.label,q.label);
    if(s.pos[0]>1) { beyondFold++; close(q.omega[2],1-s.pos[0]); }
  }
}
assert.ok(beyondFold>0);
for(const r of fan(plane,12,16,20,4)) {
  assert.equal(r.status,'boundary');
  const end=r.path.at(-1);
  close(Math.max(Math.abs(end[0]),Math.abs(end[1])),2);
  close(r.end,distance(v[12],end));
  assert.equal(r.samples.length,Math.floor(r.end*5+1e-10));
}
const edge=fan(plane,2,16,4,0.5);
assert.equal(edge.filter(r=>r.status==='boundary' && r.end===0 && !r.samples.length).length,8);
assert.ok(edge.some(r=>r.samples.some(s=>s.label===-1)));
assert.throws(()=>fan(plane,25,16,4,1));
assert.throws(()=>fan(plane,0,16,4,-1));
assert.throws(()=>prepare(v,[...faces,faces[0]],labels));
assert.throws(()=>prepare(v,faces,[]));
const samples=labels=>labels.map(label=>({label}));
assert.deepEqual(runs(samples([7,2,2,7,-1])),[
  {label:7,start:0,end:0},{label:2,start:1,end:2},
  {label:7,start:3,end:3},{label:-1,start:4,end:4}
]);
assert.deepEqual(arrivals([
  {status:'boundary',samples:samples([7,2])},
  {status:'limit',samples:samples([7,2,-1,2])},
  {status:'limit',samples:samples([7,7,2,7])},
  {status:'boundary',samples:[]}
],7),[{label:2,visited:3,ends:1,first:1,paths:[0,1]}]);
console.log('OK: geometry, boundaries, visits, ties and input checks.');

// Optional full scan. This uses only the one mesh embedded by bundle.py.
if(process.argv[2]) {
  const html=fs.readFileSync(process.argv[2],'utf8');
  const raw=JSON.parse(html.match(/id="meshData">([^<]+)<\/script>/)[1]);
  const keys=['faces','label','name','xyz'];
  if (raw.label_sided) keys.push('label_sided');
  assert.deepEqual(Object.keys(raw).sort(),keys.sort());
  const mesh=fromBase64(raw);
  const radius=mesh.diagonal*.2;
  const stats={limit:0,boundary:0,singular:0};
  for(let i=0;i<mesh.v.length;i++) {
    for(const ray of fan(mesh,i,32,16,radius)) {
      stats[ray.status]++;
      assert.ok(ray.end>=0 && ray.end<=radius);
      if(ray.status==='limit') assert.equal(ray.samples.length,16);
      close(ray.end,ray.path.slice(1).reduce((d,p,k)=>d+distance(p,ray.path[k]),0));
      for(const [j,s] of ray.samples.entries()) {
        close(s.s,(j+1)*radius/16);
        assert.ok(s.s<=ray.end+1e-8);
        const chord=distance(s.pos,mesh.v[i]);
        assert.ok(chord<=s.s+1e-8);
        close(chord,Math.hypot(...s.omega));
      }
    }
  }
  if(raw.name==='cuts_4_wolf_03' && mesh.v.length===2650) {
    const paths=id=>fan(mesh,id,32,16,radius);
    const example=paths(888);
    assert.deepEqual(example[2].samples.map(s=>s.label),[...Array(9).fill(4),...Array(7).fill(2)]);
    for(const k of [5,29]) assert.ok(example[k].samples.every(s=>s.label===4));
    assert.ok(Math.hypot(...example[5].samples.at(-1).omega)>radius*.99);
    assert.ok(Math.hypot(...example[29].samples.at(-1).omega)<radius*.04);
    assert.equal(paths(141)[20].status,'boundary');
    assert.equal(paths(141)[20].samples.length,8);
    assert.equal(paths(128)[28].samples[12].label,6);
    assert.deepEqual(stats,{limit:76917,boundary:7883,singular:0});
    if(mesh.layers.sided) {
      assert.throws(()=>fromBase64({...raw,label_sided:[]}));
      const bad=raw.label_sided.slice();
      bad[297]='torso';
      assert.throws(()=>fromBase64({...raw,label_sided:bad}));
      const {original,grouped,sided}=mesh.layers;
      const count=(arr,id)=>arr.filter(v=>v===id).length;
      assert.deepEqual([7,8,9,10,-1].map(id=>count(sided,id)),[392,335,415,460,270]);
      assert.deepEqual([count(original,-1),count(grouped,5),count(grouped,4)],[1145,875,727]);
      assert.deepEqual(Array.from(sided,regionName),raw.label_sided);
      const before=paths(297);
      mesh.labels=sided;
      const after=paths(297);
      for (const [k,r] of after.entries()) {
        assert.deepEqual(r.path,before[k].path);
        assert.deepEqual(r.samples.map(s=>s.omega),before[k].samples.map(s=>s.omega));
      }
      assert.deepEqual(arrivals(after,7).find(row=>row.label===2),
        {label:2,visited:11,ends:9,first:4,paths:[11,12]});
      const sequence=(id,k)=>runs(paths(id)[k-1].samples).map(r=>r.label);
      assert.deepEqual(sequence(297,10),[7,2,8]);
      assert.deepEqual(sequence(297,16),[7,2,7]);
      assert.deepEqual(sequence(1552,18),[7,2,7,2]);
      assert.deepEqual(sequence(1568,27),[9,3,10]);
      assert.deepEqual(sequence(21,13),[9,3,6]);
      mesh.labels=grouped;
      assert.deepEqual(sequence(1568,27),[5,3,5]);
      mesh.labels=original;
      assert.deepEqual(sequence(1568,27),[-1,3,-1]);
      console.log('OK: four legs, all presets, unmodified paths, original labels and tied first visits.');
    }
  }
  console.log(raw.name, mesh.v.length, 'vertices', stats);
}
