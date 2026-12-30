'use strict';
const assert=require('node:assert/strict');
const fs=require('node:fs');
const geo=require('./geometry.js');
const {best,order,flatten,makeBank}=require('./matching.js');

// Each spoke has two samples. Reindexing directions preserves the order of
// the radii. Neither reflecting the directions nor reversing each ray works.
const q=[7,2,2,3,3,9,9,6], shifted=[9,6,7,2,2,3,3,9];
assert.deepEqual(best(q,shifted,0,2,8),{score:1,shift:1,matches:8,common:8,ties:1});
assert.ok(best(q,[7,2,9,6,3,9,2,3],0,2,8).score<1);
assert.ok(best(q,[2,7,3,2,9,3,6,9],0,2,8).score<1);
assert.equal(best(q,[-1,-1,-1,-1,-1,-1,-1,-1],0,2,1),null);
assert.equal(best([1,-1,2,-1],[1,-1,2,-1],0,2,3),null);
assert.equal(best([1,-1,2,-1],[1,-1,2,-1],0,2,2).common,2);
assert.equal(best([1,1,1,1],[9,9,9,9],0,2,2).score,0);
assert.deepEqual(best([1,1,1,1],[1,1,1,1],0,2,2),
  {score:1,shift:0,matches:4,common:4,ties:2});
assert.deepEqual(best([7,7,-1],[-1,7,7],0,1,1),{score:1,shift:1,matches:2,common:2,ties:3});
assert.deepEqual([{matches:1,common:1,id:2},{matches:2,common:2,id:3},
  {matches:2,common:2,id:1},{matches:2,common:3,id:0}].sort(order).map(r=>r.id),[1,3,2,0]);
assert.deepEqual([...flatten([{samples:[{label:7},{label:-1}]},{samples:[]}],3)],[7,-1,-1,-1,-1,-1]);

// Independently enumerate small grids, scoring only jointly observed cells.
let seed=741;
const random=k=>(seed=(1664525*seed+1013904223)>>>0)%k;
for(let i=0;i<300;i++) {
  const n=1+random(13),m=1+random(9),size=n*m,min=1+random(size);
  const a=Array.from({length:size},()=>random(5)-1);
  const b=Array.from({length:size},()=>random(5)-1);
  const valid=[];
  for(let shift=0;shift<n;shift++) {
    const pairs=[];
    for(let k=0;k<n;k++) for(let j=0;j<m;j++) {
      const x=a[k*m+j],y=b[((k+shift)%n)*m+j];
      if(x>=0 && y>=0) pairs.push(x===y);
    }
    const matches=pairs.filter(Boolean).length,common=pairs.length;
    if(common>=min) valid.push({matches,common,shift,score:matches/common});
  }
  valid.sort((x,y)=>y.score-x.score || y.common-x.common || x.shift-y.shift);
  const expected=valid[0];
  const result=best(a,[...q,...b],q.length,m,min);
  assert.deepEqual(result,expected?{...expected,ties:valid.filter(x=>x.score===expected.score).length}:null);
}
console.log('OK: circular matching, support, ambiguity, masking and 300 independent comparisons.');

if(process.argv[2]) {
  const html=fs.readFileSync(process.argv[2],'utf8');
  const get=key=>JSON.parse(html.match(new RegExp('id="'+key+'">([^<]+)</script>'))[1]);
  const rawSource=get('meshData'),rawTarget=get('targetData'),cache=get('fanCache');
  const source=geo.fromBase64(rawSource),target=geo.fromBase64(rawTarget);
  const bank=makeBank(target,32,16,20);
  for(let i=0;i<target.v.length;i++) bank.trace(geo,i);
  const recovered=makeBank(target,32,16,20);
  const encoded=Buffer.from(bank.pack()).toString('base64');
  if(cache) assert.deepEqual(cache,{n:32,m:16,pct:20,data:encoded});
  assert.equal(recovered.unpack(encoded),true);
  assert.deepEqual(recovered.data,bank.data);
  const fan=(mesh,id)=>geo.fan(mesh,id,32,16,mesh.diagonal*20/100);
  for(const [key,labels] of Object.entries(target.layers)) {
    target.labels=labels;
    const values=bank.layer(key);
    for(let i=0;i<target.v.length;i+=31)
      assert.deepEqual(values.subarray(i*512,(i+1)*512),flatten(fan(target,i),16));
  }
  console.log('OK: target cache and layers for',target.v.length,'vertices.');
  if(rawSource.name==='cuts_4_wolf_03' && rawTarget.name==='cuts_13_dog_07' &&
     source.layers.sided && target.layers.sided) {
    source.labels=source.layers.sided;
    target.labels=target.layers.sided;
    assert.deepEqual([7,8,9,10,-1].map(id=>target.labels.filter(x=>x===id).length),[255,357,409,275,385]);
    const query=flatten(fan(source,297),16),data=bank.layer('sided');
    function rank(min) {
      const results=[];
      for(let i=0;i<target.v.length;i++) {
        const r=best(query,data,512*i,16,min);
        if(r) results.push({...r,id:i});
      }
      return results.sort(order);
    }
    const results=rank(256);
    assert.equal(results.length,2193);
    const top=results[0];
    assert.deepEqual(top,{id:1788,matches:303,common:311,shift:22,ties:1,score:303/311});
    const a=fan(source,297)[13],b=fan(target,top.id)[(13+top.shift)%32];
    assert.deepEqual(a.samples.map(s=>s.label),b.samples.map(s=>s.label));
    assert.equal(rank(128).filter(r=>r.score===1).length,27);
    console.log('OK: wolf #297 and dog #1788, paths 14 and 4, minimum coverage and ties.');
  }
}
