const $=id=>document.getElementById(id);
const elt=(tag,cls,text)=>{const e=document.createElement(tag);if(cls)e.className=cls;if(text!==undefined)e.textContent=text;return e};
const repo='https://github.com/realTaki/animake/blob/main/';
let data,lang='en',filter='all';const roleViews=new Map(),roleModes=new Map(),openExperimentDetails=new Set();let currentFigure=null;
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
function roleStates(r){
 const complete={
  id:'complete',label:data.ui.completeExport,revision:r.shortRevision,dateUTC:r.snapshot.captureUTC,
  statusLabel:data.ui.completeStatus,note:data.ui.completeNote,detail:r.notes,
  evidencePath:r.snapshot.sourceReceipt,evidenceLabel:data.ui.sourceReceipt,
  provenance:{glbSHA256:r.snapshot.glbSHA256,bytes:r.snapshot.bytes},
  views:[0,35].map(a=>({id:String(a),label:data.ui[a===0?'view0':'view35'],reference:'assets/'+r.id+'-reference.webp',render:'assets/'+r.id+'-render-'+a+'.webp',
   referenceLabel:data.ui.fixedReferenceLabel,renderLabel:{en:'Model · '+a+'°',zh:'模型 · '+a+'°'}}))
 };
 return [...(r.researchStates??[]),complete]
}
function shortDate(iso){
 const d=new Date(iso);if(!Number.isFinite(d.valueOf()))return '';
 return new Intl.DateTimeFormat(lang==='zh'?'zh-CN':'en-GB',{month:'short',day:'numeric',timeZone:'UTC'}).format(d)
}
function renderRoles(){
 const c=$('roles');c.replaceChildren();
 for(const r of data.roles){
  const states=roleStates(r),state=states.find(s=>s.id===roleModes.get(r.id))??states[0];
  const key=r.id+':'+state.id,current=state.views.find(v=>v.id===roleViews.get(key))??state.views[0];
  const card=elt('article','role-card');card.id='role-'+r.id;card.dataset.stage=state.id;
  const top=elt('div','role-head'),h=elt('h3','',r.name);
  h.prepend(elt('span','dot-role '+r.theme));top.append(h,elt('span','badge '+(state.status==='negative'?'negative':state.id==='complete'?'mixed':'active'),translate(state.statusLabel)));card.append(top);
  const modes=elt('div','role-mode'),buttons=elt('div','mode-toggle');buttons.setAttribute('role','group');buttons.setAttribute('aria-label',r.name+' · '+t('roleVersion'));
  for(const mode of states){
   const b=elt('button','',translate(mode.label));b.type='button';b.dataset.mode=mode.id;b.setAttribute('aria-pressed',String(mode.id===state.id));
   b.addEventListener('click',()=>{roleModes.set(r.id,mode.id);renderRoles();document.querySelector('#role-'+r.id+' [data-mode="'+mode.id+'"]')?.focus({preventScroll:true})});buttons.append(b)
  }
  modes.append(buttons);card.append(modes);
  const images=elt('div','role-images'+(state.id==='complete'?'':' study-images'));
  const ref=elt('div'),refPic=elt('div','role-picture'),reference=img(current.reference,r.name+' — '+translate(current.referenceLabel));
  const refLabel=elt('p','picture-label',translate(current.referenceLabel));refPic.append(reference);ref.append(refPic,refLabel);
  const model=elt('div'),modelPic=elt('div','role-picture'),actual=img(current.render,r.name+' — '+translate(current.renderLabel));
  const modelLabel=elt('p','picture-label',translate(current.renderLabel));modelPic.append(actual);model.append(modelPic,modelLabel);
  images.append(ref,model);card.append(images);
  const controls=elt('div','role-controls'),toggle=elt('div','toggle');
  toggle.setAttribute('role','group');toggle.setAttribute('aria-label',r.name+' · '+t(state.id==='complete'?'roleComparison':'pairedComparison'));
  for(const view of state.views){
   const b=elt('button','',translate(view.label));b.type='button';b.dataset.view=view.id;b.setAttribute('aria-pressed',String(view.id===current.id));
   b.addEventListener('click',()=>{
    roleViews.set(key,view.id);
    reference.src=view.reference;reference.alt=r.name+' — '+translate(view.referenceLabel);refLabel.textContent=translate(view.referenceLabel);
    actual.src=view.render;actual.alt=r.name+' — '+translate(view.renderLabel);modelLabel.textContent=translate(view.renderLabel);
    [...toggle.children].forEach(v=>v.setAttribute('aria-pressed',String(v.dataset.view===view.id)))
   });toggle.append(b)
  }
  controls.append(toggle);card.append(controls);
  const body=elt('div','role-copy'),footer=elt('div','role-footer');
  body.append(elt('p','role-stage-note',translate(state.note)));
  const snapshot=elt('details','snapshot'),closed=elt('summary','snapshot-label',state.revision+' · '+shortDate(state.dateUTC));
  closed.setAttribute('aria-label',t('snapshotOpen')+' · '+r.name);snapshot.append(closed);
  const provenance=elt('div','snapshot-body');provenance.append(elt('p','',translate(state.detail)));
  const hash=state.provenance?.glbSHA256??state.provenance?.notebookSHA256;
  if(hash){const p=elt('p','snapshot-hash',hash.slice(0,12)+'…');p.title=hash;provenance.append(p)}
  if(state.provenance?.headGLBSHA256){const p=elt('p','snapshot-hash',t('attachedHead')+' · '+state.provenance.headGLBSHA256.slice(0,12)+'…');p.title=state.provenance.headGLBSHA256;provenance.append(p)}
  if(state.evidencePath)provenance.append(link(state.evidencePath,translate(state.evidenceLabel)));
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
function rememberExperimentDetails(detail){
 if(detail.open)openExperimentDetails.add(detail.dataset.experimentId);else openExperimentDetails.delete(detail.dataset.experimentId);
}
function renderExperimentDetails(q,e){
 const d=e.details;if(!d)return null;
 const disclosure=elt('details','experiment-details');disclosure.dataset.experimentId=q.id+'/'+e.id;
 disclosure.open=openExperimentDetails.has(disclosure.dataset.experimentId);
 const toggle=elt('summary','experiment-toggle');
 toggle.append(elt('span','detail-caret'),elt('span','',t('experimentDetails')));
 toggle.setAttribute('aria-label',t('experimentDetails')+' · '+q.id+'/'+e.id+' · '+translate(e.title));
 const panel=elt('div','experiment-panel'),fields=elt('dl','experiment-fields');
 for(const [field,label] of [['question','detailQuestion'],['comparison','detailComparison'],['criteria','detailCriteria'],['conclusion','detailConclusion']]){
  const row=elt('div','experiment-field');row.append(elt('dt','',t(label)),elt('dd','',translate(d[field])));fields.append(row);
 }
 panel.append(fields,link(d.evidence,t('detailEvidence'),'detail-evidence'));
 disclosure.append(toggle,panel);
 disclosure.addEventListener('toggle',()=>{if(disclosure.isConnected)rememberExperimentDetails(disclosure)});
 return disclosure;
}
function figuresFor(qid,eid){return data.figures.filter(f=>f.qid===qid+'/'+eid)}
function renderExperimentFigures(q,e){
 const figures=figuresFor(q.id,e.id);if(!figures.length)return null;
 const strip=elt('div','experiment-media');strip.setAttribute('role','group');
 strip.setAttribute('aria-label',t('experimentFigures')+' · '+q.id+'/'+e.id);
 for(const f of figures){
  const figure=elt('figure','experiment-figure');figure.id=f.id;figure.dataset.qid=f.qid;
  const button=elt('button','experiment-thumb');button.type='button';button.setAttribute('aria-label',t('enlarge')+': '+translate(f.title));
  button.append(img('assets/'+f.id+'.webp',f.qid+' — '+translate(f.title)));
  const expand=elt('span','thumb-expand glass','↗');expand.setAttribute('aria-hidden','true');button.append(expand);
  button.addEventListener('click',()=>showFigure(f));
  const caption=elt('figcaption','experiment-figure-title',translate(f.title));caption.title=translate(f.title);
  figure.append(button,caption);strip.append(figure);
 }
 return strip;
}
function questionCount(experiments,questionId){
 const n=experiments.length,m=experiments.reduce((sum,e)=>sum+figuresFor(questionId,e.id).length,0);
 return fmt(n)+' '+t(n===1?'countExperiment':'countExperiments')+(m?' · '+fmt(m)+' '+t(m===1?'countFigure':'countFigures'):'');
}
function renderAtlas(){
 const c=$('atlas'),expanded=new Set([...c.querySelectorAll('.question-card[open]')].map(e=>e.dataset.qid));
 c.querySelectorAll('.experiment-details').forEach(rememberExperimentDetails);c.replaceChildren();
 for(const q of data.questions){
  const experiments=filter==='all'?q.experiments:q.experiments.filter(e=>e.status===filter);
  if(filter!=='all'&&!experiments.length&&q.status!==filter)continue;
  const card=elt('details','question-card');card.dataset.qid=q.id;card.open=filter!=='all'||expanded.has(q.id);
  const sum=elt('summary'),heading=elt('div','question-heading');heading.append(elt('h3','question-title',translate(q.title)));
  if(experiments.length)heading.append(elt('p','question-count',questionCount(experiments,q.id)));
  sum.append(elt('div','question-id',q.id),heading);
  const meta=elt('div','question-meta');meta.append(badge(q.status),elt('span','chevron'));sum.append(meta);card.append(sum);
  const list=elt('div','experiments');
  if(!experiments.length)list.append(elt('p','question-desc',translate(q.summary)));
  for(const e of experiments){
   const row=elt('div','experiment'),desc=elt('div','experiment-copy'),a=link(e.link,translate(e.title),'e-title experiment-link');
   a.setAttribute('aria-label',translate(e.title)+' · '+(e.link.endsWith('.ipynb')?t('notebook'):t('readExperiment')));
   desc.append(a,elt('p','e-copy',translate(e.summary)));row.append(elt('span','e-id',e.id),desc,badge(e.status));
   const media=renderExperimentFigures(q,e);if(media){row.classList.add('has-figures');if(media.childElementCount>1)row.classList.add('multi-figures');row.append(media)}
   const disclosure=renderExperimentDetails(q,e);if(disclosure)row.append(disclosure);list.append(row)
  }
  card.append(list);const control=elt('div','question-control');control.append(link(q.link,t('researchDetails')));card.append(control);c.append(card)
 }
 if(!c.childElementCount)c.append(elt('p','no-match',t('noMatch')))
}
function showFigure(f){const box=$('lightbox');currentFigure=f;const image=$('lightbox-image');image.src=`assets/${f.id}.webp`;image.alt=f.qid+' · '+translate(f.title)+' — '+translate(f.caption);$('lightbox-caption').textContent=f.qid+' · '+translate(f.title)+' — '+translate(f.caption);if(!box.open){box.showModal();$('close-lightbox').focus()}}
function renderWorkflow(){
 const c=$('workflow');c.replaceChildren();
 for(const s of data.workflow){
  const card=elt('article','step');card.title=translate(s.text);card.setAttribute('aria-label',translate(s.title)+' · '+translate(s.text));card.append(elt('span','step-num',s.n),elt('h3','',translate(s.title)));c.append(card)
 }
}
function render(){staticText();renderHero();renderRoles();renderMetrics();renderFilter();renderAtlas();renderWorkflow();if(currentFigure&&$('lightbox').open)showFigure(currentFigure);}
function revealFigureHash(){
 let id;try{id=decodeURIComponent(location.hash.slice(1))}catch{return}
 if(id==='figures'||id==='gallery'||id==='research'){
  requestAnimationFrame(()=> $('research').scrollIntoView({block:'start',behavior:'instant'}));return;
 }
 const figure=data?.figures.find(f=>f.id===id);if(!figure)return;
 if(filter!=='all'){filter='all';renderFilter();renderAtlas()}
 const target=$(figure.id);if(!target)return;
 const question=target.closest('.question-card');if(question)question.open=true;
 requestAnimationFrame(()=>{target.scrollIntoView({block:'center',behavior:'instant'});target.querySelector('button')?.focus({preventScroll:true})});
}
(async()=>{try{const res=await fetch('data.json');if(!res.ok)throw Error('data');data=await res.json();document.querySelectorAll('[data-lang]').forEach(b=>b.addEventListener('click',()=>{lang=b.dataset.lang;try{localStorage.setItem('animaker-language',lang)}catch{};render()}));$('close-lightbox').addEventListener('click',()=>$('lightbox').close());$('lightbox').addEventListener('click',e=>{if(e.target===$('lightbox'))$('lightbox').close()});$('lightbox').addEventListener('close',()=>{currentFigure=null});render();window.animakerReady=true;window.addEventListener('hashchange',revealFigureHash);revealFigureHash();const observer=new IntersectionObserver(entries=>{for(const entry of entries)if(entry.isIntersecting){document.querySelectorAll('.nav nav a,.mobile-nav a').forEach(a=>a.setAttribute('aria-current',String(a.hash==='#'+entry.target.id)))}} ,{rootMargin:'-18% 0px -70% 0px'});['studio','research','method'].forEach(id=>observer.observe($(id)));}catch(e){console.error('Animake content unavailable',e);$('studio').append(elt('p','no-match',data?t('loadingError'):'Research journal unavailable. · 研究页面暂不可用。'));}})();
