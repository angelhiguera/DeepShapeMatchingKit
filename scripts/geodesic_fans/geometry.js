/* Offline polyhedral fan sampler. xyz and arc length use the original mesh units. */
'use strict';
const Geodesics = (() => {
  const TAU = 2 * Math.PI;
  const regions = ['head','neck','torso','hindquarters','foreleg','hind leg','tail',
    'left foreleg','right foreleg','left hind leg','right hind leg'];
  const regionName = id => id===-1 ? 'unlabelled' : regions[id];
  const grouped = id => id===7 || id===8 ? 4 : id===9 || id===10 ? 5 : id;
  const sub = (a,b) => [a[0]-b[0], a[1]-b[1], a[2]-b[2]];
  const mul = (a,k) => [a[0]*k, a[1]*k, a[2]*k];
  const add = (a,b) => [a[0]+b[0], a[1]+b[1], a[2]+b[2]];
  const dot = (a,b) => a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
  const cross = (a,b) => [
    a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]
  ];
  const norm = a => Math.hypot(...a);
  function unit(a) {
    const length = norm(a);
    if (!length) throw Error('Normal o dirección degenerada.');
    return mul(a,1/length);
  }

  // At i, a triangle (i,a,b) contributes the ordered sector a -> b.
  function ring(mesh,i) {
    const links = mesh.next[i], ids = [...links.keys()];
    const endpoints = new Set(links.values());
    const starts = ids.filter(k => !endpoints.has(k));
    if (!ids.length || starts.length>1) throw Error('Anillo abierto o aislado en #'+i);
    const open = starts.length===1;
    const start = open ? starts[0] : Math.min(...ids);
    let angle=0, a=start;
    const sectors=[], seen=new Set();
    while (links.has(a) && !seen.has(a)) {
      seen.add(a);
      const b=links.get(a);
      const u=sub(mesh.v[a],mesh.v[i]), w=sub(mesh.v[b],mesh.v[i]);
      const end=angle+Math.atan2(norm(cross(u,w)),dot(u,w));
      sectors.push({a,b,start:angle,end});
      angle=end;
      a=b;
    }
    if (seen.size!==ids.length || open===(a===start))
      throw Error('Anillo no manifold en #'+i);
    return {open,angle,sectors};
  }

  function prepare(v,faces,labels) {
    if (!v.length || !faces.length || v.length!==labels.length ||
        v.some(p=>p.length!==3 || !p.every(Number.isFinite)) ||
        labels.some(l=>!Number.isInteger(l) || l< -1 || l>6))
      throw Error('Coordenadas o etiquetas no válidas.');
    const next=v.map(()=>new Map()), normals=v.map(()=>[0,0,0]);
    const lo=v[0].slice(), hi=lo.slice();
    for (const p of v) for (let k=0;k<3;k++) {
      lo[k]=Math.min(lo[k],p[k]); hi[k]=Math.max(hi[k],p[k]);
    }
    for (const f of faces) {
      if (f.length!==3 || f.some(i=>!Number.isInteger(i) || i<0 || i>=v.length))
        throw Error('Índice de triángulo no válido.');
      const [a,b,c]=f.map(i=>v[i]);
      const n=cross(sub(b,a),sub(c,a)); // twice area times face normal
      if (!norm(n)) throw Error('Triángulo degenerado.');
      f.forEach((i,k)=>{
        const j=f[(k+1)%3];
        if (next[i].has(j)) throw Error('Arista no manifold u orientación inconsistente.');
        next[i].set(j,f[(k+2)%3]);
        normals[i]=add(normals[i],n);
      });
    }
    const mesh={v,faces,labels,next,normals:normals.map(unit),diagonal:norm(sub(hi,lo))};
    mesh.rings=v.map((_,i)=>ring(mesh,i));
    mesh.boundary=[];
    next.forEach((links,i)=>{
      for (const j of links.keys()) if (!next[j].has(i)) mesh.boundary.push([i,j]);
    });
    return mesh;
  }

  function fromBase64(data) {
    const decode=(field,Type)=>{
      const raw=atob(data[field]), bytes=Uint8Array.from(raw,c=>c.charCodeAt(0));
      return new Type(bytes.buffer);
    };
    const triples=a=>{
      if (a.length%3) throw Error('Se esperaban ternas.');
      return Array.from({length:a.length/3},(_,k)=>[a[3*k],a[3*k+1],a[3*k+2]]);
    };
    const mesh=prepare(triples(decode('xyz',Float32Array)),triples(decode('faces',Uint16Array)),decode('label',Int8Array));
    mesh.layers={original:mesh.labels};
    if (data.label_sided!==undefined) {
      const names=data.label_sided;
      if (!Array.isArray(names) || names.length!==mesh.v.length)
        throw Error('Se esperaba una etiqueta lateral por vértice.');
      const sided=Int8Array.from(names,(name,i)=>{
        const id=regions.indexOf(name), original=mesh.labels[i];
        if (regionName(id)!==name || (grouped(id)!==original && !(original===-1 && id>=7)))
          throw Error('Etiqueta lateral incompatible en #'+i);
        return id;
      });
      mesh.layers.grouped=sided.map(grouped);
      mesh.layers.sided=sided;
    }
    return mesh;
  }

  // A directed ray is the positive x-axis in the unfolded triangles. Each
  // intersection has x equal to the arclength from the original vertex.
  function trace(mesh,origin,theta,count,radius) {
    const {v,labels,next}=mesh, p=v[origin], n=mesh.normals[origin];
    const r=mesh.rings[origin], eps=mesh.diagonal*1e-11;
    const turn=r.open ? Math.max(TAU,r.angle) : r.angle;
    const angle=theta*turn/TAU;
    const out={path:[p],samples:[],end:0,status:'limit',frame:null};
    const stop=status=>{out.status=status;return out;};
    if (angle>=r.angle) return stop('boundary');
    const sector=r.sectors.find(f=>angle<f.end);
    if (!sector) return stop('singular');
    const {a,b}=sector;
    const dist=(i,j)=>norm(sub(v[i],v[j]));
    const polar=(j,t)=>[dist(origin,j)*Math.cos(t),dist(origin,j)*Math.sin(t)];
    let ids=[origin,a,b], xy=[[0,0],polar(a,sector.start-angle),polar(b,sector.end-angle)];
    const initial=sub(mul(sub(v[a],p),xy[2][1]),mul(sub(v[b],p),xy[1][1]));
    const tangent=sub(initial,mul(n,dot(initial,n)));
    if (norm(tangent)<eps*mesh.diagonal) return stop('singular');
    const t=unit(tangent), lateral=cross(t,n);
    out.frame=[t,lateral,n];

    for (let hop=0;hop<=mesh.faces.length*2;hop++) {
      let edge=-1, exit=Infinity;
      for (let k=0;k<3;k++) {
        const [x,y]=xy[k], [u,w]=xy[(k+1)%3];
        if ((y<0)===(w<0)) continue;
        const s=x-y*(u-x)/(w-y);
        if (s>out.end+eps && s<exit) { edge=k; exit=s; }
      }
      if (edge<0) return stop('singular');
      const [A,B,C]=xy;
      const det=(B[1]-C[1])*(A[0]-C[0])+(C[0]-B[0])*(A[1]-C[1]);
      if (!(det>0)) return stop('singular');
      function interpolate(s) {
        const u=((B[1]-C[1])*(s-C[0])-(C[0]-B[0])*C[1])/det;
        const w=((C[1]-A[1])*(s-C[0])-(A[0]-C[0])*C[1])/det;
        const h=1-u-w;
        const pos=add(add(mul(v[ids[0]],u),mul(v[ids[1]],w)),mul(v[ids[2]],h));
        const nearest=ids[u>=w && u>=h ? 0 : w>=h ? 1 : 2];
        return {pos,label:labels[nearest]};
      }
      const end=Math.min(exit,radius);
      while (out.samples.length<count) {
        const s=(out.samples.length+1)*radius/count;
        if (s>end+eps) break;
        const {pos,label}=interpolate(s);
        const delta=sub(pos,p);
        out.samples.push({s,pos,label,omega:out.frame.map(axis=>dot(axis,delta))});
      }
      out.path.push(interpolate(end).pos);
      out.end=end;
      if (end>=radius-eps) return out;
      const j=(edge+1)%3, u=ids[edge], w=ids[j], z=next[w].get(u);
      if (z===undefined) return stop('boundary');

      // Unfold the adjacent face on the far side of the common edge.
      const W=xy[j], U=xy[edge], dx=U[0]-W[0], dy=U[1]-W[1];
      // An interior vertex hit has no unique next face under edge unfolding.
      // Never pick a continuation based on a floating point sign.
      for (const [q,id] of [[W,w],[U,u]]) {
        if (Math.hypot(q[0]-exit,q[1])<eps)
          return stop(mesh.rings[id].open?'boundary':'singular');
      }
      const length=dist(w,u);
      const along=dot(sub(v[z],v[w]),sub(v[u],v[w]))/length;
      const height=norm(cross(sub(v[u],v[w]),sub(v[z],v[w])))/length;
      const Z=[W[0]+(along*dx-height*dy)/length,W[1]+(along*dy+height*dx)/length];
      ids=[w,u,z]; xy=[W,U,Z];
    }
    return stop('singular');
  }

  function fan(mesh,origin,spokes,count,radius) {
    if (!mesh.v[origin] || !Number.isInteger(spokes) || !Number.isInteger(count) ||
        spokes<1 || count<1 || !(radius>0) || !Number.isFinite(radius))
      throw Error('Parámetros de abanico no válidos.');
    // Polar zero is the first ray, offset 3/8 of a bin from the ring seam.
    // Avoid tracing exactly along a mesh edge and keep the original ray order.
    return Array.from({length:spokes},(_,k)=>trace(mesh,origin,TAU*(k+0.375)/spokes,count,radius));
  }
  // Keep the order of samples and repeated visits to the same region.
  function runs(samples) {
    const groups=[];
    samples.forEach(({label},i)=>{
      const last=groups[groups.length-1];
      if (last && last.label===label) last.end=i;
      else groups.push({label,start:i,end:i});
    });
    return groups;
  }
  // Count each direction once per visited region. A trace stopped by a cut
  // can show a visit, but cannot tell us the label at the requested radius.
  function arrivals(rays,originLabel) {
    const records=new Map();
    rays.forEach((r,k)=>{
      const seen=new Set();
      r.samples.forEach(({label},j)=>{
        if (label<0 || label===originLabel || seen.has(label)) return;
        seen.add(label);
        if (!records.has(label)) records.set(label,{label,visited:0,ends:0,first:j,paths:[]});
        const row=records.get(label);
        row.visited++;
        if (r.status==='limit' && r.samples[r.samples.length-1].label===label) row.ends++;
        if (j<row.first) {row.first=j;row.paths=[];}
        if (j===row.first) row.paths.push(k);
      });
    });
    return [...records.values()].sort((a,b)=>a.first-b.first || a.label-b.label);
  }
  return {prepare,fromBase64,fan,regionName,runs,arrivals};
})();
if (typeof module!=='undefined') module.exports=Geodesics;
