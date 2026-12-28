const $=id=>document.getElementById(id);
const elt=(tag,cls,text)=>{const e=document.createElement(tag);if(cls)e.className=cls;if(text!==undefined)e.textContent=text;return e};
const repo='https://github.com/realTaki/Animaker/blob/main/';
let data,lang='en',filter='all';const roleViews=new Map();let currentFigure=null;
try{if(localStorage.getItem('animaker-language')==='zh')lang='zh'}catch{}
const translate=value=>typeof value==='string'?value:value?.[lang]??value?.en??'';
const t=key=>translate(data.ui[key]);
const link=(path,label,cls='inline-link')=>{const a=elt('a',cls,label);a.href=repo+path;a.target='_blank';a.rel='noopener noreferrer';a.append(elt('span','arrow','↗'));return a};
const badge=status=>elt('span','badge '+status,t(status));
const img=(path,alt,lazy=true)=>{const e=elt('img');e.src=path;e.alt=alt;e.decoding='async';if(lazy)e.loading='lazy';return e};
const fmt=n=>n.toLocaleString(lang==='zh'?'zh-CN':'en-US');
function staticText(){document.documentElement.lang=lang==='zh'?'zh-CN':'en';document.title=t('title');document.querySelectorAll('[data-t]').forEach(e=>{e.textContent=t(e.dataset.t)});document.querySelector('.skip').textContent=t('skip');document.querySelector('.brand').setAttribute('aria-label',t('homeLabel'));document.querySelector('.repo-link').setAttribute('aria-label',t('navSource'));document.querySelectorAll('.nav nav,.mobile-nav').forEach(n=>n.setAttribute('aria-label',t('navLabel')));document.querySelector('.hero-visual').setAttribute('aria-label',t('heroVisualLabel'));document.querySelector('.language').setAttribute('aria-label',t('langLabel'));$('filter').setAttribute('aria-label',t('filter'));$('close-lightbox').setAttribute('aria-label',t('close'));document.querySelectorAll('[data-lang]').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.lang===lang)));}
function renderHero(){
 const c=$('hero-portraits');c.replaceChildren();
 for(const r of data.roles){
  const a=elt('a','portrait');a.href='#role-'+r.id;a.setAttribute('aria-label',r.name+' · '+t('heroVisualLabel'));
  a.append(img('assets/'+r.id+'-render-35.webp',r.name+' — '+t('imageAlt35'),false));
  const cap=elt('span','portrait-caption glass',r.name);a.append(cap);c.append(a)
 }
}
function renderRoles(){
 const c=$('roles');c.replaceChildren();
 for(const r of data.roles){
  const card=elt('article','role-card');card.id='role-'+r.id;
  const top=elt('div','role-head'),h=elt('h3','',r.name);
  h.prepend(elt('span','dot-role '+r.theme));top.append(h,badge('active'));top.lastChild.textContent=t('roleStatus');card.append(top);
  const images=elt('div','role-images'),current=roleViews.get(r.id)??0;
  const ref=elt('div'),refPic=elt('div','role-picture'),reference=img('assets/'+r.id+'-reference.webp',r.name+' — '+t('imageAltRef'));
  refPic.append(reference);ref.append(refPic,elt('p','picture-label',t('refLabel')));
  const model=elt('div'),modelPic=elt('div','role-picture'),actual=img('assets/'+r.id+'-render-'+current+'.webp',r.name+' — '+t(current===0?'imageAltFront':'imageAlt35'));
  actual.width=800;actual.height=800;modelPic.append(actual);model.append(modelPic,elt('p','picture-label',t('renderLabel')));
  images.append(ref,model);card.append(images);
  const controls=elt('div','role-controls'),toggle=elt('div','toggle');toggle.setAttribute('role','group');toggle.setAttribute('aria-label',r.name+' · '+t('roleComparison'));
  for(const angle of [0,35]){
   const b=elt('button','',t(angle===0?'view0':'view35'));b.type='button';b.setAttribute('aria-pressed',String(angle===current));
   b.addEventListener('click',()=>{roleViews.set(r.id,angle);actual.src='assets/'+r.id+'-render-'+angle+'.webp';actual.alt=r.name+' — '+t(angle===0?'imageAltFront':'imageAlt35');[...toggle.children].forEach((q,j)=>q.setAttribute('aria-pressed',String([0,35][j]===angle)));});
   toggle.append(b)
  }
  controls.append(toggle);card.append(controls);
  const body=elt('div','role-copy'),footer=elt('div','role-footer');
  const snapshot=elt('details','snapshot'),closed=elt('summary','snapshot-label',r.shortRevision+' · '+(lang==='zh'?'12.28':'28 Dec'));
  closed.setAttribute('aria-label',t('snapshotOpen')+' · '+r.name);snapshot.append(closed);
  const provenance=elt('div','snapshot-body');
  const hash=elt('p','snapshot-hash',r.snapshot.glbSHA256.slice(0,12)+'…');hash.title=r.snapshot.glbSHA256;provenance.append(elt('p','',translate(r.notes)),hash,link(r.snapshot.sourceReceipt,t('sourceReceipt')));
  snapshot.append(provenance);footer.append(snapshot,link(r.links,t('roleOpen')));body.append(footer);card.append(body);c.append(card)
 }
}
function renderMetrics(){
 const c=$('metrics');c.replaceChildren();
 for(const m of data.metrics){
  const card=elt('article','metric-card '+m.theme),head=elt('div','metric-head');
  head.append(elt('span','metric-q',m.qid),link(m.link,'↗','metric-open'));head.lastChild.setAttribute('aria-label',translate(m.title)+' · '+t('notebook'));
  card.append(head,elt('h3','',translate(m.title)),elt('span','metric-num',m.number),elt('div','metric-unit',translate(m.value)));
  const bars=elt('div','metric-bars');bars.setAttribute('role','img');bars.setAttribute('aria-label',t('baseline')+' '+m.baseline+m.unit+', '+t('candidate')+' '+m.candidate+m.unit+' · '+t(m.direction));
  for(const [label,value,cls] of [['baseline',m.baseline,''],['candidate',m.candidate,'candidate']]){
   const track=elt('div','bar-track'),bar=elt('div','bar-fill '+cls);bar.style.setProperty('--w',String(Math.max(0,Math.min(100,value/m.max*100)))+'%');track.append(bar);track.title=t(label)+': '+value.toFixed(m.decimals)+m.unit;bars.append(track)
  }
  card.append(bars,elt('p','metric-copy',translate(m.summary)));c.append(card)
 }
}
function renderFilter(){const c=$('filter');c.replaceChildren();for(const s of ['all','positive','mixed','negative','archived','planned']){const b=elt('button','',t(s));b.type='button';b.setAttribute('aria-pressed',String(filter===s));b.addEventListener('click',()=>{filter=s;renderFilter();renderAtlas();[...c.children].find(x=>x.getAttribute('aria-pressed')==='true')?.focus()});c.append(b)}}
function renderAtlas(){
 const c=$('atlas'),expanded=new Set([...c.querySelectorAll('details[open]')].map(e=>e.dataset.qid));c.replaceChildren();
 for(const q of data.questions){
  const experiments=filter==='all'?q.experiments:q.experiments.filter(e=>e.status===filter);
  if(filter!=='all'&&!experiments.length&&q.status!==filter)continue;
  const card=elt('details','question-card');card.dataset.qid=q.id;card.open=filter!=='all'||expanded.has(q.id);
  const sum=elt('summary');sum.append(elt('div','question-id',q.id),elt('h3','question-title',translate(q.title)));
  const meta=elt('div','question-meta');meta.append(badge(q.status),elt('span','chevron'));sum.append(meta);card.append(sum);
  const list=elt('div','experiments');
  if(!experiments.length)list.append(elt('p','question-desc',translate(q.summary)));
  for(const e of experiments){
   const row=elt('div','experiment'),desc=elt('div'),a=link(e.link,translate(e.title),'e-title experiment-link');
   a.setAttribute('aria-label',translate(e.title)+' · '+(e.link.endsWith('.ipynb')?t('notebook'):t('readExperiment')));
   desc.append(a,elt('p','e-copy',translate(e.summary)));row.append(elt('span','e-id',e.id),desc,badge(e.status));list.append(row)
  }
  card.append(list);const control=elt('div','question-control');control.append(link(q.link,t('researchDetails')));card.append(control);c.append(card)
 }
 if(!c.childElementCount)c.append(elt('p','no-match',t('noMatch')))
}
function showFigure(f){const box=$('lightbox');currentFigure=f;const image=$('lightbox-image');image.src=`assets/${f.id}.webp`;image.alt=f.qid+' · '+translate(f.title)+' — '+translate(f.caption);$('lightbox-caption').textContent=f.qid+' · '+translate(f.title)+' — '+translate(f.caption);if(!box.open){box.showModal();$('close-lightbox').focus()}}
function renderGallery(){
 const c=$('gallery');c.replaceChildren();
 for(const f of data.figures){
  const card=elt('figure','gallery-card');card.style.margin='0';
  const b=elt('button','figure-button');b.type='button';b.setAttribute('aria-label',t('enlarge')+': '+translate(f.title));
  b.append(img('assets/'+f.id+'.webp',f.qid+' — '+translate(f.title)));
  const expand=elt('span','expand glass','↗');expand.setAttribute('aria-hidden','true');b.append(expand);b.addEventListener('click',()=>showFigure(f));
  const cap=elt('figcaption','figure-copy');cap.append(elt('span','metric-q',f.qid),elt('h3','',translate(f.title)));card.append(b,cap);c.append(card)
 }
}
function renderWorkflow(){
 const c=$('workflow');c.replaceChildren();
 for(const s of data.workflow){
  const card=elt('article','step');card.title=translate(s.text);card.setAttribute('aria-label',translate(s.title)+' · '+translate(s.text));card.append(elt('span','step-num',s.n),elt('h3','',translate(s.title)));c.append(card)
 }
}
function render(){staticText();renderHero();renderRoles();renderMetrics();renderFilter();renderAtlas();renderGallery();renderWorkflow();if(currentFigure&&$('lightbox').open)showFigure(currentFigure);}
(async()=>{try{const res=await fetch('data.json');if(!res.ok)throw Error('data');data=await res.json();document.querySelectorAll('[data-lang]').forEach(b=>b.addEventListener('click',()=>{lang=b.dataset.lang;try{localStorage.setItem('animaker-language',lang)}catch{};render()}));$('close-lightbox').addEventListener('click',()=>$('lightbox').close());$('lightbox').addEventListener('click',e=>{if(e.target===$('lightbox'))$('lightbox').close()});$('lightbox').addEventListener('close',()=>{currentFigure=null});render();window.animakerReady=true;const observer=new IntersectionObserver(entries=>{for(const entry of entries)if(entry.isIntersecting){document.querySelectorAll('.nav nav a,.mobile-nav a').forEach(a=>a.setAttribute('aria-current',String(a.hash==='#'+entry.target.id)))}} ,{rootMargin:'-18% 0px -70% 0px'});['studio','research','method'].forEach(id=>observer.observe($(id)));}catch(e){console.error('Animaker content unavailable',e);$('studio').append(elt('p','no-match',data?t('loadingError'):'Research journal unavailable. · 研究页面暂不可用。'));}})();
