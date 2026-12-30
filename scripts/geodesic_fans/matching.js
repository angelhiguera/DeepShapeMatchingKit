/* A descriptor is just the ordered anatomical samples on a geodesic fan. */
'use strict';
const FanMatch = (() => {
  function flatten(rays, m, out=new Int8Array(rays.length*m), offset=0) {
    out.fill(-1,offset,offset+rays.length*m);
    for(let k=0;k<rays.length;k++) {
      const row=rays[k].samples;
      for(let j=0;j<row.length;j++) out[offset+k*m+j]=row[j].label;
    }
    return out;
  }

  // At shift s, source direction k faces target direction (k+s) mod n.
  // Never permute the radii, reflect the fan or match missing observations.
  function best(query,bank,offset,m,minCommon) {
    const length=query.length;
    let matches=0, common=0, shift=0, ties=0;
    for(let start=0;start<length;start+=m) {
      let equal=0, seen=0;
      for(let i=0,j=start;i<length;i++,j++) {
        if(j===length) j=0;
        const a=query[i], b=bank[offset+j];
        if(a<0 || b<0) continue;
        seen++;
        if(a===b) equal++;
      }
      if(!seen || seen<minCommon) continue;
      const diff=equal*common-matches*seen;
      if(!common || diff>0) ties=1;
      else if(diff===0) ties++;
      else continue;
      if(diff>0 || seen>common) {
        matches=equal; common=seen; shift=start/m;
      }
    }
    return common ? {score:matches/common,shift,matches,common,ties} : null;
  }

  function order(a,b) {
    return b.matches*a.common-a.matches*b.common || b.common-a.common || a.id-b.id;
  }

  // Sample once for all layers. Each small integer represents the tuple of
  // annotations at one vertex. -1 is reserved for positions past a cut.
  function makeBank(mesh,n,m,pct) {
    const keys=Object.keys(mesh.layers);
    const lookup=Object.fromEntries(keys.map(k=>[k,[]]));
    const codes=new Map();
    const labels=Int8Array.from(mesh.v,(_,i)=>{
      const tuple=keys.map(k=>mesh.layers[k][i]).join(',');
      if(!codes.has(tuple)) {
        codes.set(tuple,codes.size);
        for(const k of keys) lookup[k].push(mesh.layers[k][i]);
      }
      return codes.get(tuple);
    });
    const data=new Int8Array(n*m*mesh.v.length);
    const grid={...mesh,labels};
    const radius=mesh.diagonal*pct/100;
    return {
      data,n,m,pct,
      trace(geo,id) {
        flatten(geo.fan(grid,id,n,m,radius),m,data,id*n*m);
      },
      layer(key) {
        const lut=lookup[key] || lookup.original;
        return data.map(i=>i<0?-1:lut[i]);
      },
      // Optional local bundle acceleration. Runs encode (length, code+1).
      pack() {
        const bytes=[];
        for(let i=0;i<data.length;) {
          let j=i+1;
          while(j<data.length && data[j]===data[i] && j-i<255) j++;
          bytes.push(j-i,data[i]+1);
          i=j;
        }
        return Uint8Array.from(bytes);
      },
      unpack(encoded) {
        const raw=atob(encoded);
        let at=0;
        for(let i=0;i<raw.length;i+=2) {
          const count=raw.charCodeAt(i), code=raw.charCodeAt(i+1)-1;
          if(!count || !(code<codes.size) || at+count>data.length) return false;
          data.fill(code,at,at+count);
          at+=count;
        }
        return at===data.length;
      }
    };
  }
  return {flatten,best,order,makeBank};
})();
if(typeof module!=='undefined') module.exports=FanMatch;
