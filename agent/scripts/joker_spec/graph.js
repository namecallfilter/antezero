{
// Bipartite view: every entity in a column on the left (grouped by family, sprite icons), every concept in a column on
// the right (grouped by vocab section, glyphs), edges between the columns. Order within a group is a few rounds of
// barycenter sorting, to cut crossings. Canvas renderer; wheel scrolls, ctrl/pinch + wheel zooms, drag pans.
const FAMC={joker:'#c8371e',card_mod:'#8a5a00',card:'#8c8c8c',tarot:'#6b3fa0',spectral:'#1f7a8c',planet:'#1f5c8a',voucher:'#2d6a3e',boss:'#4a4a4a',tag:'#b5651d',booster:'#a0527a',deck:'#556b2f',stake:'#b0a890'};
const FAMN={joker:'Jokers',tarot:'Tarots',spectral:'Spectrals',planet:'Planets',voucher:'Vouchers',card_mod:'Card mods',card:'Playing cards',tag:'Tags',boss:'Blinds',booster:'Packs',deck:'Decks',stake:'Stakes'};
const FAMO=Object.keys(FAMN);
const SECO=['suit','rank','rankclass','hand','enhancement','edition','seal','effect','timing','cond_kind','cond_token','per_count','per_zone','scale_on','reset','rarity','magnitude_token','resource','voucher_effect','pack_kind','entity_kind','concept'];
const SECN={suit:'Suits',rank:'Ranks',rankclass:'Rank classes',hand:'Poker hands',enhancement:'Enhancements',edition:'Editions',seal:'Seals',effect:'Effects',timing:'Timings',cond_kind:'Conditions',cond_token:'Condition values',per_count:'Counts',per_zone:'Count zones',scale_on:'Scales on',reset:'Resets',rarity:'Rarities',magnitude_token:'Magnitudes',resource:'Resources',voucher_effect:'Voucher effects',pack_kind:'Pack kinds',entity_kind:'Entity kinds',concept:'Game objects'};
const SUIT={Spades:['♠','#222'],Hearts:['♥','#c8371e'],Clubs:['♣','#2d6a3e'],Diamonds:['♦','#d0661a']};
const MODKEY={enhancement:v=>v==='base'?'m_base':'m_'+v,edition:v=>'e_'+v,seal:v=>'s_'+v};
const ROLEC=['#1f5c8a','#c8371e','#8a5a00','#2d6a3e','#6b3fa0','#1f7a8c','#a0527a','#b5651d','#556b2f','#4a4a4a'];
const RH=24,HH=30,XE=150,PAD=40;   // row height, group header height, entity column x (sprite centre)
let D,ents=[],cons=[],byId={},adj={},E=[],sel=null,hover=null,role='',fams=new Set(FAMO),ty=0,k=1,H=0,roleC={},drawn=false;
const cv=document.getElementById('gcv'),side=document.getElementById('bside'),$=s=>document.querySelector(s);
const esc=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const conceptName=n=>{const v=n.id.slice(n.sec.length+1);return (D.vocab[n.sec]?.[v]??v).toString().split(' (')[0]};
function layout(){
  // columns: groups in fixed order; rows inside a group sorted by barycenter of their neighbours on the other side
  const vis=n=>n.fam==='concept'||fams.has(n.fam);
  const egroups=FAMO.filter(f=>fams.has(f)).map(f=>[f,ents.filter(n=>n.fam===f)]).filter(g=>g[1].length);
  const secs=[...new Set(cons.map(n=>n.sec))].sort((a,b)=>(SECO.indexOf(a)+1||99)-(SECO.indexOf(b)+1||99));
  const cgroups=secs.map(s=>[s,cons.filter(n=>n.sec===s)]);
  const place=(groups,step)=>{let y=PAD;for(const [,ns] of groups){y+=HH;for(const n of ns){n.y=y;y+=step}y+=8}return y};
  let hE=place(egroups,RH);const nC=cons.length,nG=cgroups.length;
  const stepC=Math.max(16,(hE-PAD-nG*(HH+8))/Math.max(1,nC));place(cgroups,stepC);
  for(let it=0;it<4;it++){
    for(const [,ns] of egroups){for(const n of ns){const o=(adj[n.id]||[]).filter(e=>byId[e.o].fam==='concept');n.b=o.length?o.reduce((s,e)=>s+byId[e.o].y,0)/o.length:n.y}ns.sort((a,b)=>a.b-b.b)}
    hE=place(egroups,RH);
    for(const [,ns] of cgroups){for(const n of ns){const o=(adj[n.id]||[]).filter(e=>vis(byId[e.o]));n.b=o.length?o.reduce((s,e)=>s+byId[e.o].y,0)/o.length:n.y}ns.sort((a,b)=>a.b-b.b)}
    place(cgroups,stepC)}
  H=Math.max(hE,place(cgroups,stepC))+PAD;
  window.__bip={egroups,cgroups};
  E=D.edges.filter(([s,t])=>byId[s]&&byId[t]&&byId[t].fam==='concept'&&fams.has(byId[s].fam));
  ents.forEach(n=>n.vis=fams.has(n.fam))}
function W(){return cv.clientWidth}
function xC(){return W()-210}
function toScreen(y){return (y-ty)*k}
function draw(){if(!D||!cv.clientWidth)return;const w=cv.clientWidth,h=cv.clientHeight,dpr=devicePixelRatio||1;
  if(cv.width!==Math.round(w*dpr)||cv.height!==Math.round(h*dpr)){cv.width=w*dpr;cv.height=h*dpr}
  const c=cv.getContext('2d');c.setTransform(dpr,0,0,dpr,0,0);c.clearRect(0,0,w,h);c.imageSmoothingEnabled=false;
  const dark=getComputedStyle(document.body).color.match(/\d+/g).slice(0,3).every(v=>+v>128),ink=dark?'#ece8e2':'#111';
  const focus=sel||hover,fset=focus?new Set([focus,...(adj[focus]||[]).map(e=>e.o)]):null;
  const xc=xC(),xe=XE+22,pin={};
  if(focus){const up=[],dn=[];for(const e of adj[focus]||[]){const o=byId[e.o];if(!o||(o.fam!=='concept'&&!o.vis))continue;const y=toScreen(o.y);if(y<8)up.push(o);else if(y>h-8)dn.push(o)}
    const lay=(xs,top)=>{const byCol=[xs.filter(o=>o.fam==='concept'),xs.filter(o=>o.fam!=='concept')];for(const col of byCol){col.sort((a,b)=>top?b.y-a.y:a.y-b.y);col.forEach((o,i)=>{pin[o.id]=i<14?(top?14+i*16:h-14-i*16):null})}};
    lay(up,true);lay(dn,false)}
  const sy=n=>n.id in pin?pin[n.id]:toScreen(n.y);
  // edges
  for(const [s,t,r,wt,dot] of E){if(role&&r!==role)continue;const a=byId[s],b=byId[t],on=focus&&(s===focus||t===focus);
    if(on&&(pin[s]===null||pin[t]===null))continue;const y1=on?sy(a):toScreen(a.y),y2=on?sy(b):toScreen(b.y);if((y1<-50&&y2<-50)||(y1>h+50&&y2>h+50))continue;
    c.globalAlpha=on?Math.min(1,0.35+0.65*wt):focus?0.012:0.035+0.05*wt;c.strokeStyle=on?roleC[r]:ink;c.lineWidth=on?1.6:0.6;
    c.setLineDash(dot?[4,3]:[]);c.beginPath();c.moveTo(xe,y1);c.bezierCurveTo(xe+(xc-xe)*0.45,y1,xc-(xc-xe)*0.45,y2,xc-8,y2);c.stroke()}
  c.setLineDash([]);c.globalAlpha=1;
  // group headers
  c.font='700 11px Schibsted Grotesk,sans-serif';c.fillStyle=dark?'#a69f95':'#5d5850';c.textBaseline='middle';
  for(const [f,ns] of window.__bip.egroups){const y=toScreen(ns[0].y-HH*0.7);if(y>-20&&y<h+20){c.textAlign='left';c.fillText(FAMN[f].toUpperCase()+` · ${ns.length}`,12,y)}}
  for(const [s,ns] of window.__bip.cgroups){const y=toScreen(ns[0].y-HH*0.6);if(y>-20&&y<h+20){c.textAlign='left';c.fillText((SECN[s]??s).toUpperCase()+` · ${ns.length}`,xc-6,y)}}
  // entity rows: sprite + name
  const SPR=window.SPR;c.font='12px Schibsted Grotesk,sans-serif';
  for(const n of ents){if(!n.vis||pin[n.id]===null)continue;const y=sy(n);if(y<-20||y>h+20)continue;const dim=fset&&!fset.has(n.id);c.globalAlpha=dim?0.25:1;
    const hot=fset?.has(n.id),sp=SPR?.s[n.id],sz=Math.max(hot?(n.id in pin?14:20):0,Math.min(RH*k-2,40));
    if(n.id in pin){c.fillStyle=dark?'#211e1b':'#fff';c.globalAlpha=0.9;c.fillRect(4,y-8,XE+20,16);c.globalAlpha=1}
    if(sp&&sz>6){const [sx,sy,sw,sh]=sp,hh=sz*(sh>=90?1:0.75),ww=hh*sw/sh;c.drawImage(SPR.img,sx,sy,sw,sh,XE+10-ww/2,y-hh/2,ww,hh)}
    else{c.fillStyle=FAMC[n.fam];c.beginPath();c.arc(XE+10,y,3.5,0,7);c.fill()}
    if(n.id===sel){c.strokeStyle='#c8371e';c.lineWidth=2;c.strokeRect(6,y-RH*k/2,XE+18,RH*k)}
    if(RH*k>=11||hot){c.font=`${n.id===sel?'700 ':''}12px Schibsted Grotesk,sans-serif`;c.fillStyle=n.id===sel?'#c8371e':ink;c.textAlign='right';
      const L=(n.id in pin?(toScreen(n.y)<0?'↑ ':'↓ '):'')+(n.label.length>20?n.label.slice(0,19)+'…':n.label);c.fillText(L,XE-6,y)}}
  // concept rows: glyph + name
  for(const n of cons){if(pin[n.id]===null)continue;const y=sy(n);if(y<-20||y>h+20)continue;
    if(n.id in pin){c.fillStyle=dark?'#211e1b':'#fff';c.globalAlpha=0.9;c.fillRect(xc-8,y-8,205,16);c.globalAlpha=1}const dim=fset&&!fset.has(n.id);c.globalAlpha=dim?0.25:1;
    const v=n.id.slice(n.sec.length+1),mk=MODKEY[n.sec]?.(v),sp=mk&&SPR?.s[mk];let gx=xc+4;
    if(n.sec==='suit'&&SUIT[v]){c.font='bold 15px sans-serif';c.fillStyle=SUIT[v][1];c.textAlign='left';c.fillText(SUIT[v][0],gx-4,y);gx+=12}
    else if(n.sec==='rank'){c.font='bold 12px Schibsted Grotesk,sans-serif';c.fillStyle=ink;c.textAlign='left';c.fillText(v,gx-4,y);gx+=14}
    else if(sp){const [sx,sy,sw,sh]=sp,hh=Math.min(18,RH*k),ww=hh*sw/sh;c.drawImage(SPR.img,sx,sy,sw,sh,gx-4,y-hh/2,ww,hh);gx+=ww+2}
    else{c.fillStyle=ink;c.fillRect(gx-4,y-3,6,6);gx+=6}
    if(Math.min(RH,(H/cons.length))*k>=9||n.id===sel||fset?.has(n.id)){c.font=`${n.id===sel?'700 ':''}12px Schibsted Grotesk,sans-serif`;c.fillStyle=n.id===sel?'#c8371e':ink;c.textAlign='left';
      const L=(n.id in pin?(toScreen(n.y)<0?'↑ ':'↓ '):'')+conceptName(n);c.fillText(L.length>26?L.slice(0,25)+'…':L,gx+4,y)}}
  c.globalAlpha=1;
  // scrollbar
  const vh=h/k,sh2=Math.max(30,h*vh/H),sy2=(ty/(H-vh||1))*(h-sh2);c.fillStyle=ink;c.globalAlpha=0.15;c.fillRect(w-6,Math.max(0,sy2),4,sh2);c.globalAlpha=1;
  lastPin=pin;drawn=true}
function clampY(){const vh=cv.clientHeight/k;ty=Math.max(0,Math.min(Math.max(0,H-vh),ty))}
function fitTo(ys,y0){if(!ys.length)return;const lo=Math.min(...ys)-RH*1.5,hi=Math.max(...ys)+RH*1.5,h=cv.clientHeight;
  // zoom out to show every linked node if that stays readable (k >= 0.6); otherwise centre on the clicked node and let
  // the off-screen ones pin to the top/bottom edge
  const kf=h/(hi-lo);if(kf>=0.6){k=Math.min(1.2,kf);ty=(lo+hi)/2-h/k/2}else{k=Math.max(k,0.9);ty=y0-h/k/2}clampY()}
let lastPin={};
function pick(px,py){const xc=xC();for(const [id,yy] of Object.entries(lastPin))if(yy!=null&&Math.abs(yy-py)<8&&((byId[id].fam==='concept')===(px>xc-30)))return byId[id];
  const y=py/k+ty;const pool=px<xc-30?ents.filter(n=>n.vis):px>xc-30?cons:[];let best=null,bd=Math.max(RH/2,10/k);
  for(const n of pool){const d=Math.abs(n.y-y);if(d<bd){bd=d;best=n}}return best}
function select(id,keepView){sel=id;const n=byId[id];if(!n){side.innerHTML='';draw();return}
  if(!keepView){const ys=[n.y,...(adj[id]||[]).filter(e=>byId[e.o].fam==='concept'||byId[e.o].vis).map(e=>byId[e.o].y)];fitTo(ys,n.y)}
  panel();draw()}
function panel(){const n=byId[sel];if(!n)return;let h='';
  const link=(o,extra)=>`<a href="#" data-id="${esc(o)}">${esc(byId[o].fam==='concept'?conceptName(byId[o]):byId[o].label)}</a>${extra??''}`;
  if(n.fam==='concept'){const g={};for(const e of adj[n.id]||[])(g[e.r]??=[]).push(e);
    h=`<div class="ent"><h3>${esc(conceptName(n))}</h3><div class="legend">${esc(SECN[n.sec]??n.sec)} · <code>${esc(n.id)}</code></div><p class="gt">${esc(D.vocab[n.sec]?.[n.id.slice(n.sec.length+1)]??'')}</p>
      <div class="what"><div class="lbl">Used by ${(adj[n.id]||[]).length} entities</div>${Object.entries(g).map(([r,es])=>`<p><b>${esc(r)}</b> (${es.length})<br>${es.map(e=>link(e.o,e.w!==1?` <span class="legend">${+e.w.toFixed(3)}</span>`:'')).join(', ')}</p>`).join('')}</div></div>`}
  else{h=(window.rowHTML?window.rowHTML(n.id):'')+'<h4 class="rel">Concepts it touches</h4>';const g={};
    for(const e of adj[n.id]||[])if(byId[e.o].fam==='concept')(g[e.r]??=[]).push(e);
    h+=Object.entries(g).map(([r,es])=>`<p><b style="color:${roleC[r]}">${esc(r)}</b> ${es.map(e=>link(e.o,e.w!==1?` <span class="legend">${+e.w.toFixed(3)}</span>`:'')).join(', ')}</p>`).join('')}
  side.innerHTML=h;side.onclick=e=>{const a=e.target.closest('a[data-id]');if(a){e.preventDefault();select(a.dataset.id)}}}
window.initGraph=d=>{D=d;const N=D.nodes.map(n=>({...n}));byId=Object.fromEntries(N.map(n=>[n.id,n]));
  ents=N.filter(n=>n.fam!=='concept'&&FAMN[n.fam]);cons=N.filter(n=>n.fam==='concept');adj={};
  for(const [s,t,r,w,dot] of D.edges){if(!byId[s]||!byId[t])continue;(adj[s]??=[]).push({o:t,r,w,dot});(adj[t]??=[]).push({o:s,r,w,dot})}
  const roles=[...new Set(D.edges.map(e=>e[2]))].sort();roles.forEach((r,i)=>roleC[r]=ROLEC[i%ROLEC.length]);
  layout();
  $('#gl').innerHTML=N.map(n=>`<option value="${esc(n.fam==='concept'?n.id:n.label)}">${esc(n.fam==='concept'?SECN[n.sec]??n.sec:FAMN[n.fam])}</option>`).join('');
  $('#grole').innerHTML='<option value="">Edge role: any</option>'+roles.map(r=>`<option>${esc(r)}</option>`).join('');
  $('#gfam').innerHTML=FAMO.map(f=>`<button data-f="${f}" aria-pressed="true" style="border-color:${FAMC[f]}">${FAMN[f]}</button>`).join('');
  $('#gfam').onclick=e=>{const b=e.target.closest('button');if(!b)return;const f=b.dataset.f;fams.has(f)?fams.delete(f):fams.add(f);b.setAttribute('aria-pressed',fams.has(f));layout();clampY();draw()};
  $('#gq').onchange=()=>{const v=$('#gq').value.trim(),lv=v.toLowerCase();const n=byId[v]||N.find(x=>x.label.toLowerCase()===lv)||N.find(x=>x.fam==='concept'&&conceptName(x).toLowerCase()===lv)||N.find(x=>x.label.toLowerCase().includes(lv));if(n)select(n.id)};
  $('#grole').onchange=()=>{role=$('#grole').value;draw()};
  let drag=null,moved=false;
  cv.addEventListener('wheel',e=>{e.preventDefault();if(e.ctrlKey||e.metaKey){const r=cv.getBoundingClientRect(),py=e.clientY-r.top,y0=py/k+ty;k=Math.max(0.2,Math.min(2.5,k*Math.exp(-e.deltaY*0.002)));ty=y0-py/k}else ty+=e.deltaY/k;clampY();draw()},{passive:false});
  cv.addEventListener('pointerdown',e=>{drag={y:e.clientY,ty};moved=false;cv.setPointerCapture(e.pointerId)});
  cv.addEventListener('pointermove',e=>{const r=cv.getBoundingClientRect();if(drag){if(Math.abs(e.clientY-drag.y)>3)moved=true;ty=drag.ty-(e.clientY-drag.y)/k;clampY();draw();return}
    const n=pick(e.clientX-r.left,e.clientY-r.top);const id=n?.id??null;if(id!==hover){hover=id;cv.style.cursor=n?'pointer':'grab';if(!sel)draw()}
    cv.title=n?(n.fam==='concept'?`${conceptName(n)} · ${(adj[n.id]||[]).length} entities`:n.label):''});
  cv.addEventListener('pointerup',e=>{const r=cv.getBoundingClientRect();if(drag&&!moved){const n=pick(e.clientX-r.left,e.clientY-r.top);if(n)select(n.id);else{sel=null;side.innerHTML='<p class="legend">Click an entity or a concept.</p>';draw()}}drag=null});
  addEventListener('keydown',ev=>{if(ev.key==='Escape'&&sel&&!window.metaActive?.()){sel=null;side.innerHTML='';draw()}});
  new ResizeObserver(()=>{if(document.getElementById('bipview').style.display!=='none'){clampY();draw()}}).observe(cv.parentElement);
  side.innerHTML='<p class="legend">Click an entity or a concept. Scroll to move down the columns; ctrl + scroll to zoom.</p>'};
window.drawGraph=()=>{if(!drawn&&cv.clientWidth){k=1;ty=0}draw()};
window.selectBipartite=id=>{if(byId[id])select(id)};
}
