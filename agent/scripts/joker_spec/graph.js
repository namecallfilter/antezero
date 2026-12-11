{
const FAMC={joker:'#c8371e',card_mod:'#8a5a00',card:'#777',tarot:'#6b3fa0',spectral:'#1f7a8c',planet:'#1f5c8a',voucher:'#2d6a3e',boss:'#4a4a4a',tag:'#b5651d',booster:'#a0527a',deck:'#556b2f',stake:'#999',concept:'#111'};
const FAMN={joker:'Jokers',card_mod:'Card mods',card:'Cards',tarot:'Tarots',spectral:'Spectrals',planet:'Planets',voucher:'Vouchers',boss:'Blinds',tag:'Tags',booster:'Packs',deck:'Decks',stake:'Stakes',concept:'Concepts'};
let D,N,byId,adj,sel=null,mode='ego',role='',fams=new Set(Object.keys(FAMC)),pos=null,view=[];
const cv=document.getElementById('gcv'),side=document.getElementById('bside'),$=s=>document.querySelector(s);
const esc=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
window.initGraph=d=>{D=d;N=D.nodes;byId=Object.fromEntries(N.map(n=>[n.id,n]));adj={};
  for(const [s,t,r,w,dot] of D.edges){(adj[s]??=[]).push({o:t,r,w,dot,out:1});(adj[t]??=[]).push({o:s,r,w,dot,out:0})}
  $('#gl').innerHTML=N.map(n=>`<option value="${esc(n.id)}">${esc(n.label)}</option>`).join('');
  $('#grole').innerHTML+= [...new Set(D.edges.map(e=>e[2]))].sort().map(r=>`<option>${esc(r)}</option>`).join('');
  $('#gfam').innerHTML=Object.keys(FAMC).map(f=>`<button data-f="${f}" aria-pressed="true" style="border-color:${FAMC[f]}">${FAMN[f]}</button>`).join('');
  $('#gfam').onclick=e=>{const b=e.target.closest('button');if(!b)return;const f=b.dataset.f;fams.has(f)?fams.delete(f):fams.add(f);b.setAttribute('aria-pressed',fams.has(f));draw()};
  $('#gq').onchange=()=>{const v=$('#gq').value;const n=byId[v]||N.find(x=>x.label.toLowerCase()===v.toLowerCase());if(n)select(n.id)};
  $('#gmode').onchange=()=>{mode=$('#gmode').value;draw()};$('#grole').onchange=()=>{role=$('#grole').value;draw()};
  cv.onclick=e=>{const r=cv.getBoundingClientRect(),x=e.clientX-r.left,y=e.clientY-r.top;let best=null,bd=144;
    for(const v of view){const d=(v.x-x)**2+(v.y-y)**2;if(d<bd){bd=d;best=v}}if(best)select(best.id)};
  cv.onmousemove=e=>{const r=cv.getBoundingClientRect(),x=e.clientX-r.left,y=e.clientY-r.top;let best=null,bd=100;
    for(const v of view){const d=(v.x-x)**2+(v.y-y)**2;if(d<bd){bd=d;best=v}}cv.title=best?`${best.label}${best.info?' — '+best.info:''}`:''};
  new ResizeObserver(()=>{if(document.getElementById('bipview').style.display!=='none'&&document.getElementById('graph').style.display!=='none')draw()}).observe(cv.parentElement);
  select('c_wraith',true)};
window.drawGraph=()=>draw();window.selectBipartite=id=>select(id);
function select(id,quiet){sel=id;panel();if(!quiet)draw();else if(document.getElementById('bipview').style.display!=='none'&&document.getElementById('graph').style.display!=='none')draw()}
const ok=n=>fams.has(n.fam);
function nbrs(id){return (adj[id]||[]).filter(e=>(!role||e.r===role)&&ok(byId[e.o]))}
function proj(id){const m={};for(const e of adj[id]||[]){if(e.r==='timing')continue;for(const f of adj[e.o]||[]){if(f.o===id||byId[f.o].fam==='concept'||!ok(byId[f.o]))continue;
  if(byId[e.o].fam==='concept'){(m[f.o]??=new Set()).add(byId[e.o].label)}}}
  return Object.entries(m).map(([o,s])=>({o,shared:[...s],w:s.size})).sort((a,b)=>b.w-a.w).slice(0,60)}
function panel(){const n=byId[sel];if(!n){side.innerHTML='';return}
  let h=n.fam==='concept'?`<p><b>${esc(n.label)}</b> <span class="legend">${esc(n.sec)} concept</span></p><p class="legend">${esc(D.vocab[n.sec]?.[n.label]??'')}</p>`:(window.rowHTML?window.rowHTML(n.id):'');
  if(n.fam==='concept'){const g={};for(const e of nbrs(n.id))(g[e.r]??=[]).push(e);
    h+=Object.entries(g).map(([r,es])=>`<p><b>${esc(r)}</b> (${es.length})<br>${es.map(e=>`<a href="#" data-id="${esc(e.o)}">${esc(byId[e.o].label)}</a>${e.w!==1?' '+(+e.w.toFixed(3)):''}`).join(', ')}</p>`).join('')}
  else{const g={};for(const e of nbrs(n.id))(g[e.out?e.r:'← '+e.r]??=[]).push(e);
    h+=Object.entries(g).map(([r,es])=>`<p><b>${esc(r)}</b> (${es.length})<br>${es.slice(0,80).map(e=>`<a href="#" data-id="${esc(e.o)}">${esc(byId[e.o].label)}</a>${e.w!==1?' '+(+e.w.toFixed(3)):''}`).join(', ')}</p>`).join('');
    const p=proj(n.id).slice(0,15);if(p.length)h+=`<p><b>Related entities (shared concepts)</b><br>${p.map(x=>`<a href="#" data-id="${esc(x.o)}">${esc(byId[x.o].label)}</a> <span class="legend">${esc(x.shared.join(', '))}</span>`).join('<br>')}</p>`}
  side.innerHTML=h;side.onclick=e=>{const a=e.target.closest('a[data-id]');if(a){e.preventDefault();select(a.dataset.id)}}}
function fullLayout(){if(pos)return pos;pos={};const C=N.filter(n=>n.fam==='concept'),secs=[...new Set(C.map(n=>n.sec))];
  C.forEach((n,i)=>{const si=secs.indexOf(n.sec),a=2*Math.PI*(si+(i%7)/9)/secs.length,r=0.42+0.04*(i%3);pos[n.id]=[0.5+r*Math.cos(a),0.5+r*Math.sin(a)]});
  const E=N.filter(n=>n.fam!=='concept'),fl=Object.keys(FAMC);
  E.forEach((n,i)=>{const a=2*Math.PI*fl.indexOf(n.fam)/fl.length;pos[n.id]=[0.5+0.18*Math.cos(a)+0.03*Math.sin(i),0.5+0.18*Math.sin(a)+0.03*Math.cos(i*1.7)]});
  for(let it=0;it<8;it++)for(const n of E){let sx=0,sy=0,k=0;for(const e of adj[n.id]||[]){const p=pos[e.o];if(!p)continue;sx+=p[0];sy+=p[1];k++}
    if(k){const p=pos[n.id];pos[n.id]=[0.6*p[0]+0.4*sx/k,0.6*p[1]+0.4*sy/k]}}
  return pos}
function draw(){if(!D)return;const W=cv.parentElement.clientWidth,H=cv.parentElement.clientHeight,dpr=devicePixelRatio||1;
  cv.width=W*dpr;cv.height=H*dpr;const c=cv.getContext('2d');c.setTransform(dpr,0,0,dpr,0,0);c.clearRect(0,0,W,H);
  const dark=getComputedStyle(document.body).color.match(/\d+/g).slice(0,3).every(v=>+v>128);
  const ink=dark?'#ece8e2':'#111';view=[];const lines=[];
  if(mode==='full'){const P=fullLayout(),M=Math.min(W,H);const vis=N.filter(ok);const vs=new Set(vis.map(n=>n.id));
    for(const n of vis)view.push({id:n.id,label:n.label,x:W/2+(P[n.id][0]-0.5)*M*0.95,y:H/2+(P[n.id][1]-0.5)*M*0.95,fam:n.fam});
    const at=Object.fromEntries(view.map(v=>[v.id,v]));
    for(const [s,t,r,w,dot] of D.edges)if(vs.has(s)&&vs.has(t)&&(!role||r===role))lines.push([at[s],at[t],w,dot,sel&&(s===sel||t===sel)]);}
  else{const n=byId[sel];if(!n)return;const cx=W/2,cy=H/2;view.push({id:n.id,label:n.label,x:cx,y:cy,fam:n.fam,big:1});
    let es=mode==='proj'&&n.fam!=='concept'?proj(n.id).map(x=>({o:x.o,r:'shares '+x.w,w:x.w/ (proj(n.id)[0]?.w||1),dot:0,info:x.shared.join(', ')})):nbrs(n.id);
    es=es.slice(0,220);const R=Math.min(W,H)*0.40;
    es.sort((a,b)=>(a.r>b.r?1:-1));es.forEach((e,i)=>{const a=2*Math.PI*i/es.length-Math.PI/2,rr=R*(es.length>60?(i%2?1:0.78):1);
      const o=byId[e.o];const v={id:o.id,label:o.label,x:cx+rr*Math.cos(a),y:cy+rr*Math.sin(a),fam:o.fam,info:`${e.r}${e.w!==1?' · weight '+(+e.w.toFixed(3)):''}${e.info?' · '+e.info:''}`};view.push(v);lines.push([view[0],v,e.w,e.dot,0])})}
  for(const [a,b,w,dot,hi] of lines){c.globalAlpha=mode==='full'?(hi?0.8:0.06):Math.max(0.15,Math.min(1,0.25+w));c.strokeStyle=hi?'#c8371e':ink;
    c.lineWidth=mode==='full'?0.5:Math.max(0.6,Math.min(3,0.6+2.4*w));c.setLineDash(dot?[3,3]:[]);c.beginPath();c.moveTo(a.x,a.y);c.lineTo(b.x,b.y);c.stroke()}
  c.setLineDash([]);c.globalAlpha=1;const showLab=mode!=='full'||view.length<120;
  for(const v of view){c.fillStyle=v.fam==='concept'?(dark?'#ece8e2':'#111'):FAMC[v.fam];const r=v.big?9:mode==='full'?2.5:5;
    c.beginPath();if(v.fam==='concept')c.rect(v.x-r,v.y-r,2*r,2*r);else c.arc(v.x,v.y,r,0,7);c.fill();
    if(showLab||v.id===sel){c.fillStyle=ink;c.font=`${v.big?14:11}px Schibsted Grotesk,sans-serif`;const L=v.label.length>22?v.label.slice(0,21)+'…':v.label;
      const left=v.x<W/2-4;c.textAlign=v.big?'center':left?'right':'left';c.fillText(L,v.x+(v.big?0:left?-8:8),v.y+(v.big?-14:4))}}
  document.getElementById('gnote').dataset.n=view.length}
}
