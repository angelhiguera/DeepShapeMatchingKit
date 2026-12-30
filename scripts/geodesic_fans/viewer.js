/* Classic scripts work from a local file on macOS, with no server or CDN. */
'use strict';
(() => {
  const $ = id=>document.getElementById(id);
  const TAU=2*Math.PI, clamp=(x,low,high)=>Math.max(low,Math.min(x,high));
  const names=['Cabeza','Cuello','Torso','Grupa','Pata delantera','Pata trasera','Cola',
    'Delantera izquierda','Delantera derecha','Trasera izquierda','Trasera derecha'];
  const colors=['#487ab1','#a989cb','#219f8b','#e2a936','#e17449','#b65882','#80993c',
    '#e17449','#5385ce','#ce477b','#8655ac'];
  const ink='#142d44', blue='#193db7', muted='#52677c', yellow='#ffdf55', red='#bb2c42';
  const lines=['#224bc4','#8946ad','#067f72'];
  const labels=['Tangente','Lateral','Normal'];
  const color=id=>id<0?'#b9c9d5':colors[id], name=id=>id<0?'Sin etiqueta':names[id];
  const num=(x,d=2)=>Number(x.toFixed(d)).toString().replace('.',',').replace('-','−');
  const percent=x=>num(100*x/mesh.diagonal,3)+' %';
  const pad=x=>String(x).padStart(2,'0');
  const item=(text,c,cls='swatch')=>'<span class="item"><i class="'+cls+'" style="background-color:'+c+'"></i>'+text+'</span>';
  const badge=l=>item(name(l),color(l));
  // Origin, one-based path, selected sample, optional viewing angles in degrees.
  const presets={
    cross:[888,3,11], up:[888,6,16], round:[888,30,16], edge:[141,21,8], rump:[128,29,13,63,29],
    frontTorso:[297,14,16,-22,5], betweenFront:[297,10,16,-10,84], sameFront:[297,16,16,-15,-5], alongBorder:[1552,18,14,-15,-5],
    betweenHind:[1568,27,16,145,-35], hindTail:[21,13,16,160,-12]
  };
  const cam={};
  let mesh, meshName, wolf, rays, base, mapXY, graphXY, pending=0, dirty=true, layer;
  const state={id:0,ray:0,point:0,n:32,m:16,pct:20};
  const ray=()=>rays[state.ray];
  const sample=()=>ray().samples[state.point];
  const distance=()=>mesh.diagonal*state.pct*(state.point+1)/(100*state.m);
  const unavailable=r=>r.status==='boundary'?'Tras el borde':'Traza interrumpida';

  function ctxAt(canvas) {
    const box=canvas.getBoundingClientRect();
    const res=Math.min(2,Math.max(1.25,window.devicePixelRatio || 1));
    const w=box.width, h=box.height;
    const W=Math.round(w*res), H=Math.round(h*res);
    if (canvas.width!==W || canvas.height!==H) {canvas.width=W;canvas.height=H;}
    const c=canvas.getContext('2d');
    c.setTransform(W/w,0,0,H/h,0,0);
    c.clearRect(0,0,w,h);
    return {c,w,h,W,H};
  }
  function dot(c,x,y,r,fill,edge,width=1) {
    c.beginPath();c.arc(x,y,r,0,TAU);c.fillStyle=fill;c.fill();
    if (edge) {c.strokeStyle=edge;c.lineWidth=width;c.stroke();}
  }
  function segment(c,a,b,color,width=1) {
    c.strokeStyle=color;c.lineWidth=width;
    c.beginPath();c.moveTo(...a);c.lineTo(...b);c.stroke();
  }
  function text(c,x,y,txt,align='center',color=muted,bold=false) {
    c.font=(bold?'600 ':'')+'12px -apple-system, BlinkMacSystemFont, "Segoe UI", Arial, sans-serif';
    c.textAlign=align;c.textBaseline='middle';c.fillStyle=color;c.fillText(txt,x,y);
  }
  function pattern(c,missing=false) {
    const tile=document.createElement('canvas');tile.width=tile.height=8;
    const p=tile.getContext('2d');
    p.fillStyle=missing?'#f7f0ff':'#fdf2f1';p.fillRect(0,0,8,8);
    for(const k of [-8,0,8]) segment(p,[k,8],[k+8,0],missing?'#8860a8':'#cd8d93',1.25);
    return c.createPattern(tile,'repeat');
  }

  // The software z-buffer also gives a vertex ID per visible pixel. The
  // categorical surface and the fan sampler use the same barycentric rule.
  function raster(w,h,W,H,mesh,cam,paintVertex) {
    const layer=document.createElement('canvas');layer.width=W;layer.height=H;
    const ctx=layer.getContext('2d'),img=ctx.createImageData(W,H);
    const depth=new Float32Array(W*H).fill(-Infinity), pick=new Int32Array(W*H).fill(-1);
    const a=Math.cos(cam.yaw), b=Math.sin(cam.yaw), u=Math.cos(cam.tilt), v=Math.sin(cam.tilt);
    function rotate([x,y,z]) {const d=b*x-a*z;return [a*x+b*z,u*y-v*d,v*y+u*d];}
    const verts=mesh.v.map(rotate);
    const xs=verts.map(p=>p[0]),ys=verts.map(p=>p[1]);
    const xmin=Math.min(...xs), xmax=Math.max(...xs), ymin=Math.min(...ys), ymax=Math.max(...ys);
    const [ox,oy]=cam.center?rotate(cam.center):[(xmin+xmax)/2,(ymin+ymax)/2];
    const scale=.90*cam.zoom*Math.min(W/(xmax-xmin),H/(ymax-ymin));
    const toScreen=([x,y,z])=>[W/2+(x-ox)*scale,H/2+(y-oy)*scale,z*scale];
    const project=p=>toScreen(rotate(p));
    const pixels=verts.map(toScreen);
    const gray=$('gray').checked;
    const paint=mesh.v.map((_,i)=>{
      const s=paintVertex?paintVertex(i):gray?'#c3d0db':color(mesh.labels[i]);
      return [1,3,5].map(k=>parseInt(s.substring(k,k+2),16));
    });
    const lit=mesh.normals.map(n=>{
      const [x,y,z]=rotate(n);
      const light=(z<0?-1:1)*(-.36*x-.48*y+.80*z);
      return .68+.41*light;
    });
    for (const [i,j,k] of mesh.faces) {
      const [x,y,z]=pixels[i], [x1,y1,z1]=pixels[j], [x2,y2,z2]=pixels[k];
      const ux=x1-x, uy=y1-y, uz=z1-z, vx=x2-x, vy=y2-y, vz=z2-z;
      const nx=uy*vz-uz*vy,ny=uz*vx-ux*vz,det=ux*vy-uy*vx;
      if (Math.abs(det)<1e-8) continue;
      const flat=.70+.40*Math.sign(det)*(-.36*nx-.48*ny+.8*det)/Math.hypot(nx,ny,det);
      const x0=Math.max(0,Math.ceil(Math.min(x,x1,x2))), xMax=Math.min(W-1,Math.floor(Math.max(x,x1,x2)));
      const y0=Math.max(0,Math.ceil(Math.min(y,y1,y2))), yMax=Math.min(H-1,Math.floor(Math.max(y,y1,y2)));
      for(let py=y0;py<=yMax;py++) for(let px=x0;px<=xMax;px++) {
        const s=((px-x)*vy-(py-y)*vx)/det,t=((py-y)*ux-(px-x)*uy)/det,r=1-s-t;
        if (r< -1e-7 || s< -1e-7 || t< -1e-7) continue;
        const id=py*W+px, d=z+uz*s+vz*t;
        if (d<=depth[id]) continue;
        depth[id]=d;
        pick[id]=r>=s && r>=t ? i : s>=t ? j : k;
        const rgb=paint[pick[id]],light=.35*flat+.65*(r*lit[i]+s*lit[j]+t*lit[k]);
        for(let l=0;l<3;l++) img.data[4*id+l]=rgb[l]*light+6;
        img.data[4*id+3]=255;
      }
    }
    ctx.putImageData(img,0,0);
    const css=p=>[p[0]*w/W,p[1]*h/H];
    function visible(p) {
      const x=Math.round(p[0]),y=Math.round(p[1]);
      return x>=0 && x<W && y>=0 && y<H && depth[y*W+x]-p[2]<2.2*W/w;
    }
    // At a silhouette a rounded pixel can belong to a different leg. Check
    // the precise projected point before hiding the two selected markers.
    function markerVisible(p) {
      if (visible(p)) return true;
      const [x,y,z]=p;
      if (x<0 || x>=W || y<0 || y>=H) return false;
      for (const [i,j,k] of mesh.faces) {
        const a=pixels[i],b=pixels[j],d=pixels[k];
        if (x<Math.min(a[0],b[0],d[0]) || x>Math.max(a[0],b[0],d[0]) ||
            y<Math.min(a[1],b[1],d[1]) || y>Math.max(a[1],b[1],d[1])) continue;
        const ux=b[0]-a[0],uy=b[1]-a[1],vx=d[0]-a[0],vy=d[1]-a[1];
        const det=ux*vy-uy*vx;
        if (Math.abs(det)<1e-8) continue;
        const s=((x-a[0])*vy-(y-a[1])*vx)/det,t=((y-a[1])*ux-(x-a[0])*uy)/det;
        if (s>=0 && t>=0 && s+t<=1 && (1-s-t)*a[2]+s*b[2]+t*d[2]>z+1e-5) return false;
      }
      return true;
    }
    function hit(x,y) {
      const i=Math.round(x*W/w),j=Math.round(y*H/h);
      return i<0||i>=W||j<0||j>=H ? -1 : pick[j*W+i];
    }
    return {layer,css,visible,markerVisible,hit,project,pixels};
  }

  function paintLine(c,base,nodes,style,width,showHidden=false) {
    const {css,visible}=base;
    let hidden=false, start=null;
    function flush() {if (start) c.stroke(); start=null;}
    c.strokeStyle=style;c.lineWidth=width;
    for(let j=1;j<nodes.length;j++) {
      const a=nodes[j-1],b=nodes[j];
      const steps=Math.max(1,Math.ceil(Math.hypot(a[0]-b[0],a[1]-b[1])/2));
      let p=a;
      for (let i=1;i<=steps;i++) {
        const u=i/steps,q=[a[0]*(1-u)+b[0]*u,a[1]*(1-u)+b[1]*u,a[2]*(1-u)+b[2]*u];
        const back=!visible(q);
        if(back!==hidden) {flush();hidden=back;}
        if(!back || showHidden) {
          if(!start) {
            c.beginPath();c.setLineDash(back?[4,4]:[]);c.globalAlpha=back ? 0.54 : 1;
            c.moveTo(...css(p));start=p;
          }
          c.lineTo(...css(q));
        }
        p=q;
      }
    }
    flush(); c.setLineDash([]);c.globalAlpha=1;
  }

  function drawScene() {
    const {c,w,h,W,H}=ctxAt($('scene'));
    if (dirty || !base || W!==base.layer.width || H!==base.layer.height) {
      base=raster(w,h,W,H,mesh,cam); dirty=false;
    }
    c.drawImage(base.layer,0,0,w,h);
    const {project,visible,css,pixels}=base;
    c.lineJoin=c.lineCap='round';
    const xray=$('xray').checked;
    const path=(...args)=>paintLine(c,base,...args);
    if ($('edges').checked)
      for(const [a,b] of mesh.boundary) path([pixels[a],pixels[b]],red,2.4,xray);
    if ($('others').checked) rays.forEach((r,k)=>{
      if (k===state.ray || r.path.length<2) return;
      const p=r.path.map(project), end=p[p.length-1];
      path(p,'rgba(20,40,68,0.66)',1.15,xray);
      if(visible(end)) dot(c,...css(end),2,r.status==='boundary'?red:ink,'white',.7);
    });
    const r=ray(), nodes=r.path.map(project);
    path(nodes,'white',6,xray);path(nodes,blue,3.3,xray);
    if ($('dots').checked) for(const sample of r.samples) {
      const q=project(sample.pos);
      if(visible(q)) dot(c,...css(q),2.6,'white',blue,1.3);
    }
    if (r.status==='boundary' && nodes.length>1) {
      const q=nodes[nodes.length-1];
      if (visible(q)||xray) dot(c,...css(q),5,red,'white',2);
    }
    const p=pixels[state.id], isVisible=base.markerVisible(p);
    if(isVisible||xray) dot(c,...css(p),6.4,ink,'white',2.4);
    let sampleHidden=false;
    if(sample()) {
      const q=project(sample().pos);
      sampleHidden=!base.markerVisible(q);
      if(!sampleHidden||xray) {
        dot(c,...css(q),7.4,blue,'white',1.5);
        dot(c,...css(q),5.4,yellow);
      }
    }
    const note=$('sceneNote');
    note.hidden=isVisible && (!sampleHidden || xray);
    if(!note.hidden) note.firstElementChild.textContent=!isVisible?
      'Origen fuera de vista u oculto. Pulsa Centrar.':'Muestra oculta. Gira la malla o activa Ver a través.';
  }

  // Spoke zero points up. Each painted cell represents one discrete sample.
  function paintPolar(canvas,rays) {
    const {c,w,h}=ctxAt(canvas);
    const {n,m,point,ray:idx}=state;
    const cx=w/2,cy=h/2,R=Math.min(w/2-48,h/2-26),step=TAU/n;
    const hatch=pattern(c),singular=pattern(c,true);
    const pick=(x,y)=>{
      const d=Math.hypot(x-cx,y-cy);
      if (d>R+12 || d<3) return null;
      const a=Math.atan2(cx-x,cy-y);
      return [(Math.round(a/step)+n)%n,clamp(Math.ceil(d/R*m)-1,0,m-1)];
    };
    c.save();c.translate(cx,cy);
    const pos=(k,r)=>[-Math.sin(k*step)*r,-Math.cos(k*step)*r];
    for (let k=0;k<n;k++) {
      const r=rays[k],a=-Math.PI/2-k*step;
      for (let j=m-1;j>=0;) {
        const label=r.samples[j]?.label;
        c.fillStyle=label===undefined?(r.status==='boundary'?hatch:singular):color(label);
        c.beginPath();c.moveTo(0,0);c.arc(0,0,R*(j+1)/m,a-step/2-.002,a+step/2+.002);c.closePath();c.fill();
        do {j--;} while(j>=0 && r.samples[j]?.label===label);
      }
    }
    for (let k=0;k<n;k++) segment(c,[0,0],pos(k+.5,R),'#ffffffb0',.85);
    for (let k=1;k<=4;k++) {
      c.strokeStyle=k===4?'#16375244':'#18344942';c.lineWidth=.85;
      c.beginPath();c.arc(0,0,R*k/4,0,TAU);c.stroke();
    }
    for(const [x,y,txt] of [[0,-R-14,'0°'],[-R-22,0,'90°'],[0,R+15,'180°'],[R+24,0,'270°']])
      text(c,x,y,txt);
    const tip=pos(idx,R+4), here=pos(idx,R*(point+.5)/m);
    segment(c,[0,0],tip,'white',5);segment(c,[0,0],tip,blue,2.6);
    dot(c,0,0,5,ink,'white',1.6);
    dot(c,...here,6.6,rays[idx].samples[point]?yellow:'white',blue,2.2);
    c.restore();
    return pick;
  }

  function drawChart() {
    const {c,w,h}=ctxAt($('plot'));
    const {pct,m,point}=state,r=ray(),factor=100/mesh.diagonal,series=r.samples;
    const left=46,right=w-20,width=right-left,top=11,bottom=h-56,band=h-43;
    const data=series.map(s=>s.omega.map(y=>y*factor));
    const yvals=[0,...data.flat()];
    const roundOut=y=>Math.ceil(y/(pct/5))*pct/5;
    const max=Math.max(pct*.2,roundOut(Math.max(...yvals)));
    const min=Math.min(-pct*.2,-roundOut(-Math.min(...yvals)));
    const X=t=>left+width*t/pct, Y=y=>top+(bottom-top)*(max-y)/(max-min);
    // On the label strip select the whole cell. On the chart snap to a sample.
    graphXY=(x,y)=>{
      const k=(x-left)/width*m;
      return clamp(y>=band-2 && y<=band+15 ? Math.floor(k) : Math.round(k)-1,0,m-1);
    };
    const end=r.end*factor;
    if (r.samples.length<m) {
      c.fillStyle=pattern(c,r.status!=='boundary');
      c.fillRect(X(end),top,Math.max(0,right-X(end)),bottom-top);
    }
    for(const tick of [min,0,max]) {
      const y=Y(tick);
      segment(c,[left,y],[right,y],tick?'#e1e7ee':'#aabbcb');
      text(c,left-7,y,num(tick,2),'right');
    }
    for(let i=0;i<=4;i++) {
      const val=pct*i/4,x=X(val);
      text(c,x,h-11,num(val,3)+' %',i===4?'right':i===0?'left':'center');
    }
    for(let k=0;k<3;k++) {
      c.beginPath();c.moveTo(left,Y(0));
      data.forEach((vec,j)=>c.lineTo(X(series[j].s*factor),Y(vec[k])));
      c.strokeStyle=lines[k];c.lineWidth=2.3;c.lineJoin='round';c.stroke();
    }
    for(let j=0;j<m;j++) {
      const x=left+j*width/m;
      c.fillStyle=series[j]?color(series[j].label):pattern(c,r.status!=='boundary');
      c.fillRect(x,band,width/m-.4,13);
    }
    if (series.length<m) {
      c.setLineDash([4,3]);segment(c,[X(end),top],[X(end),bottom],red,1.5);c.setLineDash([]);
    }
    const x=X((point+1)*pct/m);
    segment(c,[x,top-5],[x,bottom+1],ink,1);
    c.strokeStyle=ink;c.lineWidth=1.6;c.strokeRect(x-width/m,band-2,width/m,17);
    if(data[point]) data[point].forEach((value,k)=>dot(c,x,Y(value),4,lines[k],'white',1.2));
  }

  function showArrivals() {
    const rows=Geodesics.arrivals(rays,mesh.labels[state.id]);
    $('arrivals').innerHTML=rows.map(({label,visited,ends,first,paths})=>{
      const links=paths.map(k=>'<button data-k="'+k+'" data-j="'+first+'" aria-label="Camino '+(k+1)+
        ', muestra '+(first+1)+'">'+(k+1)+'</button>').join('');
      return '<tr><td>'+badge(label)+'</td><td data-caption="Pasan">'+visited+'/'+state.n+
        '</td><td data-caption="Al final">'+ends+'/'+state.n+'</td><td data-caption="Primera muestra">'+
        (first+1)+' · '+percent((first+1)*mesh.diagonal*state.pct/(100*state.m))+
        '</td><td data-caption="Caminos">'+links+'</td></tr>';
    }).join('') || '<tr><td colspan="5">Sin muestras de otras regiones anotadas.</td></tr>';
  }
  $('arrivals').onclick=e=>{
    const btn=e.target.closest('button[data-k]');
    if (!btn) return;
    state.point=Number(btn.dataset.j);
    changeDirection(Number(btn.dataset.k));
  };
  let shownRay;
  function showRuns(r) {
    const box=$('runs');
    if (shownRay!==r) {
      shownRay=r;
      box.innerHTML=Geodesics.runs(r.samples).map(({start,end,label})=>{
        const a=start+1,b=end+1, range=a===b ? a : a+'–'+b;
        return '<button data-start="'+start+'" data-end="'+end+'" title="Ir a la muestra '+a+'">'+
          badge(label)+'<b>'+range+'</b></button>';
      }).join('<span class="arrow" aria-hidden="true">→</span>');
      box.hidden=!r.samples.length;
    }
    for (const btn of $('arrivals').querySelectorAll('button'))
      btn.setAttribute('aria-current',String(state.ray===+btn.dataset.k));
    for (const btn of box.querySelectorAll('button'))
      btn.setAttribute('aria-current',String(state.point>=+btn.dataset.start && state.point<=+btn.dataset.end));
  }
  $('runs').onclick=e=>{
    const btn=e.target.closest('button[data-start]');
    if (btn) {state.point=Number(btn.dataset.start);inspect();}
  };
  function updateReadout() {
    const {id,n,m,point,ray:idx,pct}=state, r=ray(),s=sample();
    $('origin').innerHTML='#'+id+' · '+badge(mesh.labels[id]);
    $('vertex').value=id;
    $('vertex').max=mesh.v.length-1;
    $('nv').textContent=n; $('mv').textContent=m; $('rv').textContent=num(pct)+' %';
    $('radius').value=pct;$('count').value=m;$('spokes').value=n;
    $('direction').max=n;$('direction').value=idx+1;
    $('sample').max=m;$('sample').value=point+1;
    const cuts=rays.filter(t=>t.status==='boundary').length;
    const bad=rays.filter(t=>t.status==='singular').length;
    $('summary').textContent=cuts+' de '+n+' caminos llegan al borde'+(bad?' · '+bad+' interrumpidos':'');
    $('rayNumber').textContent='Camino '+pad(idx+1)+' de '+n;
    $('angle').textContent=num(360*idx/n)+'°';
    $('pathId').textContent=pad(idx+1);
    $('selection').textContent=r.samples.length+' de '+m+' muestras sobre la malla';
    showRuns(r);
    $('rayState').textContent=r.status==='limit'?'Completo':(r.status==='singular'?'Interrupción':'Borde')+' a '+percent(r.end);
    $('rayState').className=r.status==='limit'?'':'alert';
    $('sampleLabel').innerHTML=s?badge(s.label):unavailable(r);
    $('sampleText').textContent='Muestra '+(point+1)+' de '+m+'  ·  r = '+percent(distance());
    $('distances').textContent=s?
      'Recorrido sobre la malla '+percent(s.s)+'   ·   Distancia en línea recta al origen '+percent(Math.hypot(...s.omega)):
      'El camino termina antes de esta muestra. Última distancia recorrida '+percent(r.end)+'.';
    $('values').innerHTML=lines.map((c,k)=>item(labels[k]+' <b>'+(s?percent(s.omega[k]):'—')+'</b>',c,'line')).join('');
    const vec=v=>v?'('+v.map(x=>num(x,6)).join('  ')+')':'—';
    $('coords').textContent=['Origen p    '+vec(mesh.v[id]),'Muestra q   '+vec(s?.pos),
      'Arco r      '+(s?num(s.s,6):'—'),'Distancia 3D '+(s?num(Math.hypot(...s.omega),6):'—'),'t           '+vec(r.frame?.[0]),
      'b           '+vec(r.frame?.[1]),'n           '+vec(r.frame?.[2]),
      'ω(q)        '+vec(s?.omega),'Diagonal    '+num(mesh.diagonal,6)].join('\n');
    $('sample').setAttribute('aria-valuetext',$('sampleText').textContent+', '+$('sampleLabel').textContent);
    $('direction').setAttribute('aria-valuetext',$('rayNumber').textContent+', '+$('angle').textContent);
  }

  function draw() {
    pending=0;
    if (!mesh || !$('scene').clientWidth) return;
    drawScene();mapXY=paintPolar($('polar'),rays);drawChart();
    comparison.draw();
  }
  function render(newBase=false) {
    dirty=dirty||newBase;
    if (!pending) pending=requestAnimationFrame(draw);
  }
  function flush() {
    if (pending) cancelAnimationFrame(pending);
    draw();
  }
  function inspect() {updateReadout();comparison.inspect();render();}
  function trace() {
    rays=Geodesics.fan(mesh,state.id,state.n,state.m,mesh.diagonal*state.pct/100);
    showArrivals();
    comparison.update(wolf,layer,rays);
    inspect();
  }
  function center(cam,mesh,id) {
    const normal=mesh.normals[id];
    cam.yaw=Math.atan2(normal[0],-normal[2]);
    cam.tilt=Math.asin(clamp(normal[1],-1,1));
    cam.center=mesh.v[id];cam.zoom=clamp(35/state.pct,1.4,6);
  }
  function frame() {
    center(cam,mesh,state.id);render(true);
  }
  function fit() {
    const view=wolf && presets[$('preset').value];
    const [yaw,tilt]=view && view.length===5 ? view.slice(3).map(a=>a*TAU/360) : [0.48,0.1];
    Object.assign(cam,{yaw,tilt,zoom:1,center:null});
    dirty=true;
    flush();
  }
  function choose(id,focus=false) {
    if (!Number.isInteger(id)||id<0||id>=mesh.v.length) {
      $('vertex').value=state.id;
      return;
    }
    $('preset').value='free';state.id=id;
    trace();
    if(focus) frame();
  }
  function preset(key) {
    if (!Object.prototype.hasOwnProperty.call(presets,key)) return;
    const [id,k,j]=presets[key];
    Object.assign(state,{id,ray:k-1,point:j-1,n:32,m:16,pct:20});
    $('preset').value=key;
    $('xray').checked=key==='round'||key==='rump';
    trace();fit();
  }
  function reset() {
    for(const k of ['others','dots','edges']) $(k).checked=true;
    $('gray').checked=false;$('xray').checked=false;
    comparison.reset();
    setLayer(mesh.layers.sided ? 'sided' : 'original');
    if(wolf) preset(comparison.active() ? 'frontTorso' : mesh.layers.sided ? 'betweenFront' : 'cross');
    else {
      Object.assign(state,{id:0,ray:0,point:7,n:16,m:12,pct:4});
      trace();fit();
    }
  }

  function setLayer(key) {
    const sided=$('layers').querySelector('[data-layer="sided"]');
    sided.disabled=comparison.active() && !comparison.hasSides();
    sided.title=sided.disabled?'Faltan etiquetas laterales en el destino.':'Distinguir la izquierda y la derecha del animal';
    if(key==='sided' && sided.disabled) key='grouped';
    layer=key;
    mesh.labels=mesh.layers[layer];
    dirty=true;
    for (const btn of $('layers').querySelectorAll('button'))
      btn.setAttribute('aria-pressed',String(btn.dataset.layer===layer));
    const known=mesh.labels.reduce((sum,id)=>sum+(id>=0),0);
    $('coverage').textContent=known+' de '+mesh.labels.length+' vértices anotados'+(comparison.active()?' en el origen':'')+
      (key==='sided'?' · Lados del animal':'');
    const all=[...new Set([...mesh.labels,...comparison.labels(key)])].sort((a,b)=>a-b);
    $('legend').innerHTML=all.filter(l=>l>=0).map(badge).join('')+(all.includes(-1)?badge(-1):'')+
      '<span class="item"><i class="swatch missing"></i>Tras el borde</span>';
  }
  for (const btn of $('layers').querySelectorAll('button')) btn.onclick=()=>{
    setLayer(btn.dataset.layer);
    trace();
    flush();
  };
  const comparison=createComparison({$,state,render,flush,center,ctxAt,raster,paintLine,paintPolar,dot,
    linkSurface,name,color,badge,num,ink,blue,yellow,clamp,unavailable,
    refresh() {setLayer(layer);trace();flush();}});
  function setup(data,other=null,cache=null) {
    const next=Geodesics.fromBase64(data);
    mesh=next;meshName=data.name;
    wolf=meshName==='cuts_4_wolf_03' && mesh.v.length===2650;
    $('meshName').textContent=wolf?'Validación · Lobo 03 · Corte 4':meshName;
    $('sourceTitle').textContent=wolf?'Lobo 03':'Origen';
    $('meshSize').textContent=(wolf?'Corte 4 · ':'')+mesh.v.length.toLocaleString('es-ES')+' vértices · '+mesh.faces.length.toLocaleString('es-ES')+' triángulos';
    $('preset').disabled=!wolf;
    $('legExamples').hidden=$('legExamples').disabled=!wolf;
    $('layers').hidden=!mesh.layers.sided;
    $('legHelp').hidden=!wolf || !mesh.layers.sided;
    $('start').hidden=true;$('lab').hidden=false;$('actions').hidden=false;
    $('notice').hidden=true;
    comparison.load(other,cache);
    reset();
  }
  function reportError(e) {
    $('notice').textContent='No se ha podido abrir la malla. '+e.message;
    $('notice').hidden=false;
  }
  const dog='cuts_13_dog_07', wolfCut='cuts_4_wolf_03';
  let targets=[];
  function choices(list,active) {
    targets=list;
    $('fileSelect').hidden=list.length<2;
    $('targetList').textContent='';
    list.forEach((m,k)=>$('targetList').add(new Option(m.name,k,false,m===active)));
  }
  $('targetList').onchange=e=>{
    try {
      comparison.load(targets[+e.target.value]);setLayer(layer);trace();flush();
      $('notice').hidden=true;
    } catch (e) {reportError(e);}
  };
  async function loadLocal(input,destination) {
    try {
      const file=input.files[0];if(!file) return;
      const content=await file.text();
      // Only parse JSON data. Never inject markup or run scripts from the input.
      const raw=content.match(/<script\b[^>]*\bid=["'](?:payload|meshData)["'][^>]*>([\s\S]*?)<\/script>/i);
      const other=content.match(/<script\b[^>]*\bid=["']targetData["'][^>]*>([\s\S]*?)<\/script>/i);
      const data=JSON.parse(raw?raw[1]:content);
      const meshes=data.pairs?data.pairs.flatMap(p=>p.meshes||p):[data];
      const embedded=other && JSON.parse(other[1]);
      if(embedded) meshes.push(embedded);
      const unique=[...new Map(meshes.map(m=>[m.name,m])).values()];
      const chosen=embedded?meshes[0]:unique.find(m=>m.name===wolfCut)||unique[0];
      if (!chosen?.xyz || !chosen?.faces || !chosen?.label || !chosen?.name)
        throw Error('Se esperaba un informe de PartialSMAL o una malla JSON.');
      const list=unique.filter(m=>m.name!==(destination?meshName:chosen.name));
      if(destination && !list.length) list.push(chosen);
      const target=list.find(m=>m.name===dog)||list[0];
      if(destination) {
        comparison.load(target);
        setLayer(layer);trace();flush();
      } else setup(chosen,target);
      choices(list,target);
      $('notice').hidden=true;
    } catch (e) {reportError(e);}
    finally {input.value='';}
  }
  $('source').onchange=e=>loadLocal(e.target,false);
  $('targetFile').onchange=e=>loadLocal(e.target,true);
  $('reset').onclick=reset;
  $('preset').onchange=e=>preset(e.target.value);
  $('vertex').onchange=e=>choose(e.target.valueAsNumber,true);
  $('vertex').onkeydown=e=>{if(e.key==='Enter') e.target.blur();};
  for (const [id,prop] of [['spokes','n'],['count','m'],['radius','pct']]) {
    $(id).oninput=e=>{
      const val=Number(e.target.value);
      if(prop==='n') state.ray=Math.round(state.ray*val/state.n)%val;
      if(prop==='m') state.point=clamp(Math.round((state.point+1)*val/state.m)-1,0,val-1);
      state[prop]=val;$('preset').value='free';trace();
    };
  }
  function changeDirection(k) {
    state.ray=(k+state.n)%state.n;$('preset').value='free';inspect();
  }
  $('direction').oninput=e=>changeDirection(Number(e.target.value)-1);
  $('prev').onclick=()=>changeDirection(state.ray-1);
  $('next').onclick=()=>changeDirection(state.ray+1);
  $('opposite').onclick=()=>changeDirection(state.ray+state.n/2);
  $('sample').oninput=e=>{state.point=Number(e.target.value)-1;inspect();};
  $('fit').onclick=fit;$('focus').onclick=frame;
  for(const key of ['others','dots','edges','gray','xray']) $(key).onchange=()=>render(key==='gray');
  function local(el,e) {const r=el.getBoundingClientRect();return [e.clientX-r.left,e.clientY-r.top];}
  function linkSurface(canvas,tip,cam,screen,describe,select,redraw,minus,plus) {
    function zoom(k) {cam.zoom=clamp(cam.zoom*k,.52,9);redraw();}
    plus.onclick=()=>zoom(1.2);minus.onclick=()=>zoom(1/1.2);
    canvas.addEventListener('wheel',e=>{
      if(!screen()) return;
      e.preventDefault();zoom(Math.exp(clamp(-e.deltaY*.0015,-.4,.4)));
    },{passive:false});
    let drag=null;
    canvas.onpointerdown=e=>{
      if(!screen() || !e.isPrimary || e.button!==0) return;
      canvas.setPointerCapture(e.pointerId);
      tip.hidden=true;
      drag={x:e.clientX,y:e.clientY,yaw:cam.yaw,tilt:cam.tilt,moved:false};
    };
    canvas.onpointermove=e=>{
      if(!screen() || !e.isPrimary) return;
      if(!drag) {
        const id=screen().hit(...local(canvas,e));
        tip.hidden=id<0;
        if(id>=0) tip.textContent=describe(id);
        return;
      }
      const dx=e.clientX-drag.x,dy=e.clientY-drag.y;
      if(Math.hypot(dx,dy)>4) drag.moved=true;
      if(!drag.moved) return;
      cam.yaw=drag.yaw-dx*.009;cam.tilt=clamp(drag.tilt-dy*.009,-Math.PI/2,Math.PI/2);
      redraw();
    };
    canvas.onpointerup=e=>{
      if(!drag || !e.isPrimary) return;
      if(!drag.moved && screen()) {
        const id=screen().hit(...local(canvas,e));
        if(id>=0) select(id);
      }
      drag=null;
    };
    canvas.onpointercancel=()=>{drag=null;};canvas.onpointerleave=()=>{tip.hidden=true;};
  }
  linkSurface($('scene'),$('tip'),cam,()=>base,id=>'#'+id+' · '+name(mesh.labels[id]),
    id=>choose(id),()=>render(true),$('minus'),$('plus'));
  for(const key of ['polar','plot','otherMap']) {
    const el=$(key);
    function select(e) {
      const [x,y]=local(el,e);
      if(key!=='plot') {
        const ij=key==='polar'?mapXY(x,y):comparison.pick(x,y);if(!ij)return;
        state.ray=ij[0];state.point=ij[1];$('preset').value='free';
      } else state.point=graphXY(x,y);
      inspect();
    }
    el.onpointerdown=e=>{if(e.isPrimary && mapXY){el.setPointerCapture(e.pointerId);select(e);}};
    el.onpointermove=e=>{if(el.hasPointerCapture(e.pointerId)) select(e);};
  }

  for(const key of ['stripA','stripB']) $(key).onclick=e=>{
    if(e.target.dataset.index!==undefined) { state.point=+e.target.dataset.index;inspect(); }
  };
  function csv() {
    const header='origin,origin_label,path,angle_deg,spokes,samples,radius_pct,diagonal,stop,arc_end,sample,arc_requested,valid,x,y,z,label,t,b,n';
    const extended=!!mesh.layers.sided;
    const rows=[header+(extended?',layer,origin_region,region':'')];
    rays.forEach((r,k)=>{
      for(let j=0;j<state.m;j++) {
        const s=r.samples[j];
        const row=[state.id,mesh.labels[state.id],k+1,360*k/state.n,state.n,state.m,state.pct,
          mesh.diagonal,r.status,r.end,j+1,mesh.diagonal*state.pct*(j+1)/(100*state.m),s?1:0];
        row.push(...(s?[...s.pos,s.label,...s.omega]:Array(7).fill('')));
        if (extended) row.push(layer,Geodesics.regionName(mesh.labels[state.id]),s?Geodesics.regionName(s.label):'');
        rows.push(row.join(','));
      }
    });
    const a=document.createElement('a');
    a.download=meshName.replace(/[^a-zA-Z0-9_-]/g,'_')+'_v'+state.id+(extended?'_'+layer:'')+'_fan.csv';
    a.href=URL.createObjectURL(new Blob([rows.join('\r\n')+'\r\n'],{type:'text/csv;charset=utf-8'}));
    document.body.appendChild(a);a.click();a.remove();
    setTimeout(()=>URL.revokeObjectURL(a.href),1000);
  }
  $('csv').onclick=csv;
  window.addEventListener('beforeprint',flush);
  window.addEventListener('resize',()=>render(true));
  if (typeof ResizeObserver!=='undefined') new ResizeObserver(()=>render(true)).observe($('surface'));
  try {
    const initial=JSON.parse($('meshData').textContent);
    if (initial) setup(initial,JSON.parse($('targetData').textContent),JSON.parse($('fanCache').textContent));
  } catch (e) {reportError(e);}
})();
