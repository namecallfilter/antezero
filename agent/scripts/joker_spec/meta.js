{
// Entity metagraph: entities only, linked when they share a concept (IDF-weighted), plus directed `produces` links.
// Live d3-force layout on a canvas; clicking a node keeps the whole graph and pulls its neighbourhood in around it.
const FAMC={joker:'#c8371e',card_mod:'#8a5a00',card:'#8c8c8c',tarot:'#6b3fa0',spectral:'#1f7a8c',planet:'#1f5c8a',voucher:'#2d6a3e',boss:'#4a4a4a',tag:'#b5651d',booster:'#a0527a',deck:'#556b2f',stake:'#b0a890'};
const FAMN={joker:'Jokers',card_mod:'Card mods',card:'Cards',tarot:'Tarots',spectral:'Spectrals',planet:'Planets',voucher:'Vouchers',boss:'Blinds',tag:'Tags',booster:'Packs',deck:'Decks',stake:'Stakes'};
const PROD_SCALE=10;   // a produces link of weight w counts as PROD_SCALE * w against the minimum-weight slider
const $=s=>document.querySelector(s),esc=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
let D,nodes,byId,links=[],adj={},secOn=new Set(),useProd=true,minW=4,sel=null,hover=null,hoverEdge=null,sim,T=d3.zoomIdentity,camGoal=null,camUntil=0,userZoomed=false,labelOf={};
const cv=document.getElementById('mcv'),side=document.getElementById('side');
const reduce=matchMedia('(prefers-reduced-motion: reduce)').matches;
function sections(){return [...new Set(Object.keys(D.meta.idf).map(c=>c.split(':')[0]))].sort()}
function build(){
  // one-mode projection over the enabled concept sections
  const P=D.meta.profiles,idf=D.meta.idf,by={};
  for(const [k,cs] of Object.entries(P))for(const [c,r,w] of cs){if(!secOn.has(c.split(':')[0])||!(idf[c]>0))continue;(by[c]??=[]).push([k,r,w])}
  const pair=new Map();
  for(const [c,ms] of Object.entries(by))for(let i=0;i<ms.length;i++)for(let j=i+1;j<ms.length;j++){
    const [a,ra,wa]=ms[i],[b,rb,wb]=ms[j],key=a<b?a+'|'+b:b+'|'+a,w=idf[c]*wa*wb;
    let e=pair.get(key);if(!e){e={a:a<b?a:b,b:a<b?b:a,w:0,shared:[],kind:'share'};pair.set(key,e)}
    e.w+=w;e.shared.push({c,ra:a<b?ra:rb,rb:a<b?rb:ra,w})}
  links=[...pair.values()].filter(e=>e.w>=minW&&shown(e.a)&&shown(e.b));
  if(useProd)for(const p of D.meta.produces)if(shown(p.a)&&shown(p.b)&&(PROD_SCALE*p.weight>=minW||p.weight>=1))links.push({a:p.a,b:p.b,w:PROD_SCALE*p.weight,raw:p.weight,role:p.role,kind:'prod',shared:[]});
  for(const e of links){e.shared.sort((x,y)=>y.w-x.w);e.source=e.a;e.target=e.b}
  adj={};for(const e of links){(adj[e.a]??=[]).push(e);(adj[e.b]??=[]).push(e)}
  $('#mcount').textContent=`${nodes.length} entities · ${links.filter(e=>e.kind==='share').length} shared-concept edges · ${links.filter(e=>e.kind==='prod').length} produces edges`;
  restart(0.6)}
let wmaxL=1;
// while a node is focused, the rest of the graph's springs go slack so its neighbours can take their ring slots
let hl=null,hlSet=null;const famOff=new Set();const shown=id=>!famOff.has(byId[id]?.fam);
function bigOf(n){return n.id===sel?2.8:sel&&adj[sel]?.some(e=>e.a===n.id||e.b===n.id)?1.5:n.id===hover?1.3:1}
window.conceptKnown=c=>D?.meta.idf[c]!==undefined;
window.focusEntity=id=>{if(window.metaActive())focus(id);else window.selectBipartite?.(id)};
window.highlightConcept=c=>{hl=c;hlSet=c?new Set(Object.entries(D.meta.profiles).filter(([k,cs])=>cs.some(x=>x[0]===c)).map(([k])=>k)):null;
  $('#hlbar').innerHTML=c?`Highlighting <b>${hlSet.size}</b> entities with <b>${esc(labelOf[c]??c)}</b> · <a href="#" id="hlclr">clear</a>`:'';
  if(c){$('#hlclr').onclick=e=>{e.preventDefault();for(const x of document.querySelectorAll('.ent .chip[data-c]'))x.setAttribute('aria-pressed',false);window.highlightConcept(null)}}
  if(!window.metaActive()&&c)window.selectBipartite?.(c);draw()};
function linkStrength(e){const base=0.02+0.5*e.w/wmaxL/Math.sqrt(Math.min(adj[e.a].length,adj[e.b].length));return sel?base*0.04:base}
function restart(alpha){
  const wmax=wmaxL=Math.max(1,...links.map(e=>e.w));
  if(!sim){sim=d3.forceSimulation(nodes).velocityDecay(0.35).on('tick',draw);}
  sim.nodes(nodes)
    .force('link',d3.forceLink(links).id(d=>d.id).distance(e=>e.kind==='prod'?60:30+60*(1-e.w/wmax)).strength(linkStrength))
    .force('charge',d3.forceManyBody().strength(-28).distanceMax(400))
    .force('x',d3.forceX(0).strength(0.03)).force('y',d3.forceY(0).strength(0.03))
    .force('collide',d3.forceCollide(8));
  applyFocus();sim.alpha(alpha).restart();if(reduce){sim.stop();for(let i=0;i<300;i++)sim.tick();draw()}}
function nbrs(id){return (adj[id]||[]).map(e=>({e,o:e.a===id?e.b:e.a})).sort((x,y)=>y.e.w-x.e.w)}
function applyFocus(){
  for(const n of nodes){n.fx=n.pinned?n.fx:null;n.fy=n.pinned?n.fy:null}
  sim.force('link')?.strength(linkStrength);
  if(!sel){sim.force('fx',null);sim.force('fy',null);sim.force('out',null);return}
  const s=byId[sel],nb=nbrs(sel),near=new Map(nb.map(x=>[x.o,x.e.w])),wmax=nb.length?nb[0].e.w:1,goal={};
  s.fx=0;s.fy=0;
  // neighbours: each gets a slot on a ring around the clicked node, radius ~ 1/weight (strongest closest), angles
  // spread evenly in the order they already sit (so they don't cross over); everyone else is pushed outward
  const ang=n=>Math.atan2(n.y-s.y,n.x-s.x);
  nb.map(x=>byId[x.o]).sort((p,q)=>ang(p)-ang(q)).forEach((n,i,arr)=>{const r=60+190*(1-near.get(n.id)/wmax)+(i%2)*18,t=2*Math.PI*i/arr.length;goal[n.id]=[r*Math.cos(t),r*Math.sin(t)]});
  sim.force('fx',d3.forceX(n=>goal[n.id]?.[0]??0).strength(n=>goal[n.id]?0.35:0));
  sim.force('fy',d3.forceY(n=>goal[n.id]?.[1]??0).strength(n=>goal[n.id]?0.35:0));
  sim.force('out',d3.forceRadial(560,0,0).strength(n=>n.id===sel||near.has(n.id)?0:0.12));}
function focus(id){sel=id;userZoomed=false;applyFocus();sim.alpha(0.9).restart();camUntil=performance.now()+2600;panel();if(reduce){sim.stop();for(let i=0;i<200;i++)sim.tick();fitTo(focusSet(),true);draw()}}
function release(){sel=null;applyFocus();sim.alpha(0.6).restart();camUntil=performance.now()+2200;userZoomed=false;side.innerHTML='<p class="legend">Click an entity to pull its neighbours in.</p>';if(reduce){sim.stop();for(let i=0;i<200;i++)sim.tick();fitTo(nodes,true);draw()}}
function focusSet(){return sel?[byId[sel],...nbrs(sel).map(x=>byId[x.o])]:nodes}
function fitTo(ns,instant){const W=cv.clientWidth,H=cv.clientHeight;if(!W||!ns.length)return;
  let x0=1e9,y0=1e9,x1=-1e9,y1=-1e9;for(const n of ns){x0=Math.min(x0,n.x);y0=Math.min(y0,n.y);x1=Math.max(x1,n.x);y1=Math.max(y1,n.y)}
  if(sel&&ns[0]?.id===sel){const c=ns[0],r=Math.max(c.x-x0,x1-c.x,c.y-y0,y1-c.y);x0=c.x-r;x1=c.x+r;y0=c.y-r;y1=c.y+r}   // the selected node sits at the centre
  const k=Math.min(4,0.85*Math.min(W/Math.max(60,x1-x0),H/Math.max(60,y1-y0)));
  camGoal=d3.zoomIdentity.translate(W/2-k*(x0+x1)/2,H/2-k*(y0+y1)/2).scale(k);
  if(instant){T=camGoal;d3.select(cv).call(zoom.transform,T)}}
const zoom=d3.zoom().scaleExtent([0.08,8]).on('zoom',ev=>{T=ev.transform;if(ev.sourceEvent){userZoomed=true}draw()});
function nodeAt(px,py){const [x,y]=T.invert([px,py]);let best=null,bd=Math.max(9/T.k,8/Math.sqrt(T.k))**2;for(const n of nodes){if(!shown(n.id))continue;const d=(n.x-x)**2+(n.y-y)**2;if(d<bd){bd=d;best=n}}return best}
function edgeAt(px,py){if(!sel)return null;const [x,y]=T.invert([px,py]);let best=null,bd=6/T.k;
  for(const {e} of nbrs(sel)){const a=e.source,b=e.target,dx=b.x-a.x,dy=b.y-a.y,L=dx*dx+dy*dy||1,t=Math.max(0,Math.min(1,((x-a.x)*dx+(y-a.y)*dy)/L)),d=Math.hypot(a.x+t*dx-x,a.y+t*dy-y);if(d<bd){bd=d;best=e}}return best}
const cname=c=>{const [sec,...v]=c.split(':');return v.join(':').replace(/_/g,' ')};
function edgeLabel(e,short){if(e.kind==='prod')return `${e.role} · ${+e.raw.toFixed(3)}`;
  if(short)return cname(e.shared[0].c)+(e.shared.length>1?` +${e.shared.length-1}`:'');
  return e.shared.slice(0,8).map(x=>`${labelOf[x.c]??x.c} (${x.ra===x.rb?x.ra:x.ra+'/'+x.rb})`).join(', ')}
function draw(){
  const W=cv.clientWidth,H=cv.clientHeight,dpr=devicePixelRatio||1;if(!W)return;
  if(cv.width!==Math.round(W*dpr)){cv.width=W*dpr;cv.height=H*dpr}
  const now=performance.now();
  if(!userZoomed&&now<camUntil){fitTo(focusSet());if(camGoal){const t=0.12;   // ease the camera toward the fit of the focus set
    T=d3.zoomIdentity.translate(T.x+(camGoal.x-T.x)*t,T.y+(camGoal.y-T.y)*t).scale(T.k*Math.pow(camGoal.k/T.k,t));d3.select(cv).property('__zoom',T)}}
  const c=cv.getContext('2d');c.setTransform(dpr,0,0,dpr,0,0);c.clearRect(0,0,W,H);
  const dark=getComputedStyle(document.body).color.match(/\d+/g).slice(0,3).every(v=>+v>128),ink=dark?'#ece8e2':'#111',hi='#c8371e';
  c.save();c.translate(T.x,T.y);c.scale(T.k,T.k);
  const near=sel?new Set([sel,...nbrs(sel).map(x=>x.o)]):null,wmax=Math.max(1,...links.map(e=>e.w));
  for(const e of links){const on=sel&&(e.a===sel||e.b===sel);if(sel&&!on){c.globalAlpha=0.025}else c.globalAlpha=sel?0.85:Math.min(0.5,0.04+0.4*e.w/wmax);
    c.strokeStyle=on?hi:(e.kind==='prod'?'#6b3fa0':ink);c.lineWidth=(on?0.8+2.4*e.w/wmax:0.4+1.2*e.w/wmax)/Math.sqrt(T.k);
    c.setLineDash(e.kind==='prod'||e.raw<1?[3/T.k,3/T.k]:[]);c.beginPath();c.moveTo(e.source.x,e.source.y);c.lineTo(e.target.x,e.target.y);c.stroke();
    if(e.kind==='prod'&&on){const a=Math.atan2(e.target.y-e.source.y,e.target.x-e.source.x),r=7;c.setLineDash([]);c.beginPath();c.moveTo(e.target.x-r*Math.cos(a),e.target.y-r*Math.sin(a));c.lineTo(e.target.x-(r+6/T.k)*Math.cos(a-0.4),e.target.y-(r+6/T.k)*Math.sin(a-0.4));c.lineTo(e.target.x-(r+6/T.k)*Math.cos(a+0.4),e.target.y-(r+6/T.k)*Math.sin(a+0.4));c.fillStyle=hi;c.fill()}}
  c.setLineDash([]);
  const SPR=window.SPR;c.imageSmoothingEnabled=false;
  const order=sel?[...nodes.filter(n=>!near.has(n.id)),...nodes.filter(n=>near.has(n.id)&&n.id!==sel),byId[sel]]:nodes;
  for(const n of order){if(!shown(n.id))continue;const dim=hlSet?!hlSet.has(n.id):near&&!near.has(n.id);c.globalAlpha=dim?(hlSet?0.1:0.18):1;
    const sp=SPR?.s[n.id],big=bigOf(n);
    if(sp){const [sx,sy,sw,sh]=sp,hh=14*big*(sh>=90?1:0.62)/Math.sqrt(T.k),ww=hh*sw/sh;
      c.drawImage(SPR.img,sx,sy,sw,sh,n.x-ww/2,n.y-hh/2,ww,hh);
      c.lineWidth=(n.id===sel?2.4:hlSet&&!dim?2.2:1.1)/T.k/ (sel||hlSet?1:1);c.strokeStyle=hlSet&&!dim?'#e0a000':FAMC[n.fam];c.strokeRect(n.x-ww/2,n.y-hh/2,ww,hh)}
    else{c.fillStyle=FAMC[n.fam];const r=(n.id===sel?8:n.id===hover?6:4)/Math.sqrt(T.k);c.beginPath();c.arc(n.x,n.y,r,0,7);c.fill();
      if(n.id===sel||(hlSet&&!dim)){c.lineWidth=2/T.k;c.strokeStyle=hlSet&&!dim?'#e0a000':ink;c.stroke()}}}
  c.restore();c.globalAlpha=1;
  // labels in screen space
  c.font='12px Schibsted Grotesk,sans-serif';c.textBaseline='middle';
  const lab=n=>{const [x,y]=T.apply([n.x,n.y]);if(x<-50||y<-20||x>W+50||y>H+20)return;c.fillStyle=ink;c.textAlign='left';
    const sp=window.SPR?.s[n.id],dx=sp?7*bigOf(n)*Math.sqrt(T.k)*(sp[3]>=90?1:0.62)*sp[2]/sp[3]+4:7;
    const L=n.label.length>24?n.label.slice(0,23)+'…':n.label;c.lineWidth=3;c.strokeStyle=dark?'#211e1b':'#fff';c.strokeText(L,x+dx,y);c.fillText(L,x+dx,y)};
  if(sel){const nb=nbrs(sel);nb.slice(0,40).forEach(x=>lab(byId[x.o]));lab(byId[sel]);
    c.font='11px Schibsted Grotesk,sans-serif';c.textAlign='center';
    const placed=[];   // label the strongest edges near their far end; skip a label that would overlap one already drawn
    nb.slice(0,14).forEach(({e,o})=>{if(e===hoverEdge)return;const a=byId[sel],b=byId[o],[x,y]=T.apply([a.x+0.62*(b.x-a.x),a.y+0.62*(b.y-a.y)]);
      if(placed.some(([px,py])=>Math.abs(px-x)<90&&Math.abs(py-y)<14))return;placed.push([x,y]);
      const t=edgeLabel(e,true);c.lineWidth=3;c.strokeStyle=dark?'#211e1b':'#fff';c.strokeText(t,x,y);c.fillStyle=hi;c.fillText(t,x,y)})}
  else if(hlSet&&hlSet.size<=60)for(const id of hlSet)lab(byId[id]);
  else if(T.k>1.6)for(const n of nodes)lab(n);
  if(hover&&hover!==sel)lab(byId[hover]);
  if(hoverEdge){const e=hoverEdge,[x,y]=T.apply([(e.source.x+e.target.x)/2,(e.source.y+e.target.y)/2]);const t=`${byId[e.a].label} – ${byId[e.b].label}: ${edgeLabel(e,false)}`;
    c.font='12px Schibsted Grotesk,sans-serif';const w=Math.min(W-20,c.measureText(t).width+12);const bx=Math.max(4,Math.min(W-w-4,x-w/2));
    c.fillStyle=dark?'#211e1b':'#fff';c.globalAlpha=0.95;c.fillRect(bx,y-26,w,20);c.globalAlpha=1;c.fillStyle=ink;c.textAlign='left';c.fillText(t,bx+6,y-16,w-12)}
  if(!userZoomed&&now<camUntil&&sim.alpha()<sim.alphaMin())requestAnimationFrame(draw)}
function panel(){if(!sel){return}
  const n=byId[sel];let h=(window.rowHTML?window.rowHTML(sel):`<p><b>${esc(n.label)}</b></p>`)+'<h4 class="rel">Related</h4>';
  const nb=nbrs(sel),groups={},prodOut=[],prodIn=[];
  for(const {e,o} of nb){if(e.kind==='prod'){(e.a===sel?prodOut:prodIn).push([o,e]);continue}
    for(const s of e.shared)(groups[s.c]??=[]).push([o,e,s])}
  h+=`<p class="legend">${nb.length} neighbours at minimum weight ${minW}</p>`;
  const G=Object.entries(groups).map(([c,xs])=>[c,xs.sort((a,b)=>b[1].w-a[1].w),xs.reduce((s,x)=>s+x[2].w,0)]).sort((a,b)=>b[2]-a[2]);
  const link=(o,w)=>`<a href="#" data-id="${esc(o)}">${esc(byId[o].label)}</a> <span class="legend">${(+w.toFixed(2))}</span>`;
  if(prodOut.length)h+=`<p><b>produces →</b> (${prodOut.length})<br>${prodOut.slice(0,40).map(([o,e])=>link(o,e.raw)).join(', ')}</p>`;
  if(prodIn.length)h+=`<p><b>← produced by</b> (${prodIn.length})<br>${prodIn.slice(0,40).map(([o,e])=>link(o,e.raw)).join(', ')}</p>`;
  h+=G.map(([c,xs])=>`<p><b>${esc(labelOf[c]??c)}</b> <span class="legend">${esc(c)} · idf ${(+D.meta.idf[c].toFixed(2))} · ${esc(xs[0][1].a===sel?xs[0][2].ra:xs[0][2].rb)} here</span><br>${xs.slice(0,30).map(([o,e])=>link(o,e.w)).join(', ')}${xs.length>30?` +${xs.length-30} more`:''}</p>`).join('');
  side.innerHTML=h;side.onclick=e=>{const a=e.target.closest('a[data-id]');if(a){e.preventDefault();if(window.metaActive())focus(a.dataset.id);else window.selectBipartite?.(a.dataset.id)}}}
window.initMeta=d=>{
  D=d;const lab=Object.fromEntries(D.nodes.map(n=>[n.id,n.label]));
  for(const n of D.nodes)if(n.fam==='concept'){const v=n.id.slice(n.sec.length+1);labelOf[n.id]=`${n.sec} ${D.vocab[n.sec]?.[v]??v}`.replace(/_/g,' ')}
  nodes=Object.keys(D.meta.profiles).map((k,i)=>({id:k,label:lab[k]??k,fam:D.rows.find(r=>r.key===k)?.fam??'card',x:Math.cos(i)*200*Math.sqrt(i/415),y:Math.sin(i)*200*Math.sqrt(i/415)}));
  byId=Object.fromEntries(nodes.map(n=>[n.id,n]));
  for(const s of sections())secOn.add(s);
  $('#msec').innerHTML=sections().map(s=>`<button data-s="${esc(s)}" aria-pressed="true">${esc(s.replace(/_/g,' '))}</button>`).join('')+`<button data-s="__prod" aria-pressed="true">produces links</button>`;
  $('#msec').onclick=e=>{const b=e.target.closest('button');if(!b)return;const s=b.dataset.s;
    if(s==='__prod'){useProd=!useProd;b.setAttribute('aria-pressed',useProd)}else{secOn.has(s)?secOn.delete(s):secOn.add(s);b.setAttribute('aria-pressed',secOn.has(s))}build();if(sel)panel()};
  const mw=$('#mminw');mw.value=minW;$('#mminv').textContent=minW;mw.oninput=()=>{minW=+mw.value;$('#mminv').textContent=minW;build();if(sel)panel()};
  $('#mq').onchange=()=>{const v=$('#mq').value.trim().toLowerCase();const n=byId[$('#mq').value]||nodes.find(x=>x.label.toLowerCase()===v)||nodes.find(x=>x.label.toLowerCase().includes(v));if(n)focus(n.id)};
  $('#ml').innerHTML=nodes.map(n=>`<option value="${esc(n.label)}">${esc(FAMN[n.fam]??n.fam)}</option>`).join('');
  $('#mlegend').innerHTML=Object.entries(FAMC).map(([f,c])=>`<button data-f="${f}" aria-pressed="true"><i style="background:${c}"></i>${FAMN[f]}</button>`).join('');
  $('#mlegend').onclick=e=>{const b=e.target.closest('button');if(!b)return;const f=b.dataset.f;famOff.has(f)?famOff.delete(f):famOff.add(f);b.setAttribute('aria-pressed',!famOff.has(f));if(sel&&famOff.has(byId[sel].fam))release();build();if(sel)panel()};
  const sc=d3.select(cv);let dragged=false;
  sc.call(d3.drag().container(cv).subject(ev=>{const n=nodeAt(ev.x,ev.y);if(!n)return null;const [x,y]=T.apply([n.x,n.y]);n.__sx=x;n.__sy=y;return {x,y,n}})
    .on('start',ev=>{dragged=false;if(!ev.active)sim.alphaTarget(0.25).restart();const n=ev.subject.n;n.fx=n.x;n.fy=n.y})
    .on('drag',ev=>{dragged=true;const [x,y]=T.invert([ev.x,ev.y]);ev.subject.n.fx=x;ev.subject.n.fy=y})
    .on('end',ev=>{if(!ev.active)sim.alphaTarget(0);const n=ev.subject.n;if(n.id!==sel){n.fx=null;n.fy=null}else{n.fx=0;n.fy=0}
      if(!dragged)focus(n.id)})).call(zoom).on('dblclick.zoom',null);
  sc.on('click',ev=>{if(ev.defaultPrevented)return;const [px,py]=d3.pointer(ev);if(!nodeAt(px,py)&&sel)release()});
  const tip=$('#mtip');
  sc.on('mouseleave',()=>{tip.style.display='none'});
  sc.on('mousemove',ev=>{const [px,py]=d3.pointer(ev);const n=nodeAt(px,py);const e=n?null:edgeAt(px,py);
    if(n&&window.entityTip){tip.innerHTML=window.entityTip(n.id);tip.style.display='block';const W=cv.clientWidth,tw=tip.offsetWidth,th=tip.offsetHeight;
      tip.style.left=Math.max(4,Math.min(W-tw-4,px+16))+'px';tip.style.top=(py+16+th>cv.clientHeight?py-th-12:py+16)+'px'}else tip.style.display='none';
    if((n?.id??null)!==hover||e!==hoverEdge){hover=n?.id??null;hoverEdge=e;cv.style.cursor=n?'pointer':'grab';draw()}});
  addEventListener('keydown',ev=>{if(ev.key!=='Escape'||!window.metaActive())return;if(hl){for(const x of document.querySelectorAll('.ent .chip[data-c]'))x.setAttribute('aria-pressed',false);window.highlightConcept(null)}else if(sel)release()});
  new ResizeObserver(()=>{if(window.metaActive())draw()}).observe(cv.parentElement);
  build();setTimeout(()=>{fitTo(nodes,true);draw()},50)};
window.drawMeta=()=>{if(!sim)return;if(!camGoal)fitTo(nodes,true);draw()};
}
