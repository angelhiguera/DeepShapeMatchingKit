/* Target selection, comparison, and the synchronized second view. */
'use strict';
function createComparison({$,state,render,flush,center,ctxAt,raster,paintLine,paintPolar,dot,
                           linkSurface,name,color,badge,num,ink,blue,yellow,unavailable,refresh}) {
  const cam={};
  let target,enabled=false,base,mapPick,dirty=true,initialBank,bank,activeKey,columns;
  let rays,aligned,rows=[],ranked=[],selected=-1,timer,ready=false;
  const active=()=>enabled && !!target;
  const hasSides=()=>!!target?.layers.sided;
  const labels=key=>active()?(target.layers[key]||target.layers.original):[];
  const pct=s=>num(s*100,2)+' %';
  const redraw=()=>{dirty=true;render();};
  const stops=['29245d','235cae','19afa9','f5dc57','f25b26','b60d35']
    .map(s=>[0,2,4].map(i=>parseInt(s.slice(i,i+2),16)));
  const colors=Array.from({length:501},(_,j)=>{
    const i=Math.min(4,Math.floor(j/100)),u=j/100-i;
    return '#'+stops[i].map((x,k)=>Math.round(x+u*(stops[i+1][k]-x)).toString(16).padStart(2,'0')).join('');
  });
  const heat=i=>rows[i]?colors[Math.round(rows[i].score*500)]:'#bbc5cf';
  function fit() {
    Object.assign(cam,{yaw:target?.dog ? 2.85 : .48,tilt:target?.dog ? .27 : .1,zoom:1,center:null});
    redraw();
  }
  function toggle(value) {
    clearTimeout(timer);
    enabled=value;
    $('lab').classList.toggle('paired',active());
    $('mode').hidden=!target;
    $('mode').textContent=active()?'Una malla':'Comparar mallas';
    $('mapTitle').textContent=active()?'Abanico de origen':'Mapa polar';
  }
  function load(data,cache) {
    const next=data?Geodesics.fromBase64(data):null;
    target=next;
    bank=initialBank=activeKey=columns=base=null;
    toggle(!!target);
    if(!target) return;
    target.dog=data.name==='cuts_13_dog_07' && target.v.length===2746;
    $('destTitle').textContent=target.dog?'Perro 07':data.name;
    $('targetID').max=target.v.length-1;
    if(cache && cache.n===32 && cache.m===16 && cache.pct===20) {
      const initial=FanMatch.makeBank(target,32,16,20);
      if(initial.unpack(cache.data)) {initial.next=target.v.length;initialBank=initial;}
    }
    fit();
  }
  function reset() {
    $('minimum').value='50';
    $('paint').selectedIndex=0;
    $('showRay').checked=false;
    setPaint();
    fit();
  }
  $('mode').onclick=()=>{toggle(!enabled);refresh();};
  $('otherFit').onclick=fit;
  $('otherFocus').onclick=()=>{
    if(selected>=0) {center(cam,target,selected);redraw();}
  };
  function setPaint() {
    const anatomy=$('paint').value==='label';
    $('scale').hidden=anatomy;
    $('emptyKey').hidden=anatomy;
    redraw();
  }
  $('paint').onchange=setPaint;
  $('showRay').onchange=()=>render();
  $('minimum').onchange=refresh;
  $('targetID').onchange=e=>select(e.target.valueAsNumber);
  $('targetID').onkeydown=e=>{if(e.key==='Enter') e.target.blur();};
  $('leaders').onclick=e=>{
    const button=e.target.closest('button');
    if(button) select(+button.dataset.id);
  };
  linkSurface($('otherScene'),$('otherTip'),cam,()=>base,
    id=>'#'+id+' · '+name(target.labels[id])+' · '+(rows[id]?pct(rows[id].score):ready?'Sin puntuación':'Calculando…'),
    id=>select(id),redraw,$('otherMinus'),$('otherPlus'));

  function waiting(task,index=0) {
    $('waiting').hidden=false;
    $('task').textContent=task;
    $('progress').value=index/target.v.length;
  }
  // Work in short batches. Changing the query cancels the previous ranking.
  // An existing target bank can resume tracing at the first unprocessed vertex.
  function update(wolf,key,source) {
    if(!active()) return;
    clearTimeout(timer);
    rays=source;
    target.labels=labels(key);
    $('exampleNote').hidden=!(target.dog && wolf);
    $('otherTip').hidden=true;
    const {n,m,pct:radius}=state;
    const matches=b=>b && b.n===n && b.m===m && b.pct===radius;
    const total=target.v.length;
    if(!matches(bank)) {
      if(matches(initialBank)) bank=initialBank;
      else {
        bank=FanMatch.makeBank(target,n,m,radius);
        bank.next=0;
      }
      columns=null;
    }
    ready=false;selected=-1;aligned=null;mapPick=null;ranked=[];rows=[];
    dirty=true;
    $('leaders').textContent='';$('otherFocus').disabled=true;
    $('targetID').value='';$('targetID').disabled=true;
    $('candidate').hidden=true;$('score').textContent='';
    $('searchInfo').textContent='';
    $('evidence').textContent='Comparando con '+total+' vértices…';
    $('targetDetail').textContent=(target.dog?'Corte 13 · ':'')+total+' vértices';
    const query=FanMatch.flatten(source,m);
    const known=query.reduce((count,l)=>count+(l>=0),0);
    const threshold=Math.ceil(n*m*Number($('minimum').value)/100);
    const scores=new Array(total).fill(null);
    const results=[];
    function finish() {
      ranked=results.sort(FanMatch.order);
      ready=true;rows=scores;dirty=true;
      $('targetID').disabled=false;
      $('waiting').hidden=true;
      const best=ranked[0];
      const ties=best?ranked.filter(r=>r.score===best.score).length:0;
      $('searchInfo').textContent=ranked.length+' de '+total+' con puntuación'+
        (ties>1?' · '+ties+' empatan en el máximo':'');
      $('leaders').innerHTML=ranked.slice(0,5).map((r,k)=>
        '<button data-id="'+r.id+'">'+(k===0?'Mejor · ':'')+'#'+r.id+' <b>'+pct(r.score)+'</b></button>').join('');
      if(best) select(best.id);
      else {
        $('evidence').textContent=known<threshold ?
          'El origen solo tiene '+known+' de '+(n*m)+' muestras anotadas. Se requieren '+threshold+'. Prueba a bajar el mínimo.' :
          'Ningún candidato alcanza el mínimo. Prueba a reducirlo o cambia de origen.';
        $('targetDetail').textContent='Sin candidatos comparables';
        inspect();
      }
      flush();
    }
    if(known<threshold) {finish();return;}
    let id=0;
    function rank() {
      const until=performance.now()+19;
      if(!columns || activeKey!==key) {columns=bank.layer(key);activeKey=key;}
      while(id<total) {
        const r=FanMatch.best(query,columns,id*n*m,m,threshold);
        if(r) {r.id=id;scores[id]=r;results.push(r);}
        ++id;
        if(id%16===0 && performance.now()>until) break;
      }
      if(id<total) {
        waiting('Comparando abanicos…',id);
        timer=setTimeout(rank,0);
      } else finish();
    }
    function trace() {
      const until=performance.now()+20;
      while(bank.next<total && performance.now()<until) {
        bank.trace(Geodesics,bank.next++);
      }
      if(bank.next<total) {
        waiting('Trazando los caminos del destino · '+Math.floor(100*bank.next/total)+' %',bank.next);
        timer=setTimeout(trace,0);
      } else {
        if(n===32 && m===16 && radius===20) initialBank=bank;
        rank();
      }
    }
    if(bank.next<total) {
      waiting('Preparando los abanicos del destino…',bank.next);
      timer=setTimeout(trace,95);
    } else {
      waiting('Comparando abanicos…');
      timer=setTimeout(rank,0);
    }
  }

  function select(id) {
    if(!ready || !Number.isInteger(id) || id<0 || id>=target.v.length) {
      $('targetID').value=selected<0?'':selected;
      return;
    }
    selected=id;
    $('targetID').value=id;
    $('otherFocus').disabled=false;
    $('candidate').hidden=false;
    $('candidate').innerHTML='#'+id+' · '+badge(target.labels[id]);
    for(const b of $('leaders').querySelectorAll('button'))
      b.setAttribute('aria-pressed',String(+b.dataset.id===id));
    const r=rows[id];
    $('score').textContent=r?pct(r.score):'—';
    const {n,m,pct:radius}=state;
    if(!r) {
      aligned=null;
      $('evidence').textContent='El candidato #'+id+' no alcanza el mínimo de muestras comparables.';
      $('targetDetail').textContent='Sin puntuación · Selecciona otro vértice o baja el mínimo';
    } else {
      const fan=Geodesics.fan(target,id,n,m,target.diagonal*radius/100);
      aligned=fan.map((_,k)=>fan[(k+r.shift)%n]);
      $('targetDetail').textContent=(target.dog?'Corte 13 · ':'')+(r===ranked[0]?'Mejor candidato':'Selección manual')+
        ' · '+r.matches+' de '+r.common+' etiquetas coinciden';
      $('evidence').innerHTML='<b>#'+state.id+' → #'+id+'</b> &nbsp; '+r.matches+
        ' coincidencias · '+(r.common-r.matches)+' diferencias · '+(n*m-r.common)+' sin comparar'+
        ' &nbsp; <b>'+r.common+'/'+(n*m)+' comparables</b>';
    }
    inspect();render();
  }

  function strip(el,ray) {
    el.textContent='';
    const cells=document.createDocumentFragment();
    for(let j=0;j<state.m;j++) {
      const sample=ray.samples[j], cell=document.createElement('i');
      cell.dataset.index=j;
      if(sample) cell.style.backgroundColor=color(sample.label);
      else cell.className='missing';
      if(j===state.point) cell.classList.add('active');
      cell.title='Muestra '+(j+1)+' · '+(sample?name(sample.label):unavailable(ray));
      cells.appendChild(cell);
    }
    el.appendChild(cells);
  }
  function inspect() {
    if(!active()) return;
    $('noPair').hidden=!!aligned;
    $('refRead').hidden=!aligned;
    $('pairReading').hidden=!aligned;
    if(!aligned) {
      $('rotation').textContent='';$('statusTag').textContent='';
      $('noPair').textContent=ready?'Sin alineación válida para este mínimo.':'Calculando la alineación…';
      return;
    }
    const {n,ray:k,point:j}=state, r=rows[selected];
    const other=(k+r.shift)%n;
    const src=rays[k], ref=aligned[k], a=src.samples[j], b=ref.samples[j];
    $('rotation').textContent='Camino 1 del origen ↔ '+(r.shift+1)+' del destino · Desfase de '+num(r.shift*360/n,2)+'°'+
      (r.ties>1?' · '+r.ties+' giros empatados':'');
    $('statusTag').textContent='Camino '+(k+1)+' ↔ '+(other+1);
    $('refPath').textContent='Camino de destino '+(other+1);
    $('refSample').innerHTML=b?badge(b.label):unavailable(ref);
    const status=!a || !b || a.label<0 || b.label<0?'Sin comparar':a.label===b.label?'Coinciden':'Distintas';
    $('refStatus').textContent='Muestra '+(j+1)+' · '+status;
    const describe=(r,s)=>s?name(s.label):unavailable(r);
    $('samplePair').textContent='Muestra '+(j+1)+' · '+describe(src,a)+' ↔ '+describe(ref,b)+' · '+status;
    $('labelA').textContent='Origen '+(k+1);$('labelB').textContent='Destino '+(other+1);
    strip($('stripA'),src);strip($('stripB'),ref);
  }
  function draw() {
    if(!active() || !$('otherScene').clientWidth) return;
    const {c,w,h,W,H}=ctxAt($('otherScene'));
    if(!base || dirty || W!==base.layer.width || H!==base.layer.height) {
      base=raster(w,h,W,H,target,cam,$('paint').value==='score'?heat:i=>color(target.labels[i]));
      dirty=false;
    }
    c.drawImage(base.layer,0,0,w,h);
    $('hiddenTarget').hidden=true;
    if(aligned) {
      mapPick=paintPolar($('otherMap'),aligned);
      if($('showRay').checked) {
        const ray=aligned[state.ray], p=ray.path.map(base.project),sample=ray.samples[state.point];
        c.lineJoin=c.lineCap='round';
        paintLine(c,base,p,'white',5);paintLine(c,base,p,blue,2.5);
        if(sample) {
          const point=base.project(sample.pos);
          if(base.markerVisible(point)) dot(c,...base.css(point),5,yellow,blue,2);
        }
      }
    } else {
      mapPick=null;ctxAt($('otherMap'));
    }
    if(selected<0) return;
    const p=base.pixels[selected];
    const show=base.markerVisible(p);
    $('hiddenTarget').hidden=show;
    const [x,y]=base.css(p);
    if(!show) c.setLineDash([3,3]);
    dot(c,x,y,8.5,show?'white':'#ffffff77',ink,1.8);
    c.setLineDash([]);
    if(show) dot(c,x,y,4.7,ink);
  }
  return {active,hasSides,labels,load,reset,update,inspect,draw,pick:(x,y)=>mapPick?.(x,y)};
}
