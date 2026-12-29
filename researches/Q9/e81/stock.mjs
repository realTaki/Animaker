import * as T from 'three';import {GLTFLoader} from 'three/examples/jsm/loaders/GLTFLoader.js';
const cfg=window.CFG,loader=new GLTFLoader(),cell=350,WW=cell*3,HH=cell*6;
const scene=new T.Scene();scene.background=new T.Color(0xeeece8);scene.add(new T.HemisphereLight(0xffffff,0x90909c,1.5));let sun=new T.DirectionalLight(0xfff8ef,2.0);sun.position.set(-3,5,4);scene.add(sun);
const ren=new T.WebGLRenderer({antialias:true,preserveDrawingBuffer:true});ren.setSize(WW,HH);ren.setScissorTest(true);ren.outputColorSpace=T.SRGBColorSpace;ren.toneMapping=T.NoToneMapping;document.body.style.margin=0;document.body.appendChild(ren.domElement);
const bytes=s=>{let raw=atob(s),d=new Uint8Array(raw.length);for(let i=0;i<raw.length;i++)d[i]=raw.charCodeAt(i);return d.buffer},parse=s=>new Promise((ok,no)=>loader.parse(bytes(s),'',ok,no));
function seek(g,clip,t){let m=new T.AnimationMixer(g.scene);const c=g.animations.find(q=>q.name===clip);if(!c)throw Error(clip);let a=m.clipAction(c);a.setLoop(T.LoopOnce,1);a.clampWhenFinished=true;a.play();m.setTime(t);g.scene.updateMatrixWorld(true);g.scene.traverse(o=>{if(o.isSkinnedMesh)o.skeleton.update()});return m;}
function cam(mode){const center=mode===0?new T.Vector3(0,.80,.02):new T.Vector3(0,1.22,.08),span=mode===0?1.76:1.02,d=mode===0?new T.Vector3(0,.03,1):new T.Vector3(.65,.08,1),s=span/2,c=new T.OrthographicCamera(-s,s,s,-s,.001,8);c.position.copy(center).addScaledVector(d.normalize(),3);c.lookAt(center);return c;}
(async()=>{let result={three:T.REVISION,arms:{},boardFrames:cfg.boardIndices.map(k=>cfg.roster[k].label),scope:'Actual ordinary full native Manju all75 mesh owners; T original target Step context (different arm motion, not ideal target), A mapped segment orientations, B engineered source-normalized wrist reach; all eleven affected native owners CPU vs live actual stock world position readback.'};let ai=0;
for(const arm of ['T','A','B']){
 const clip=arm==='T'?'Step in place and return':'e81_normalized_wrist_reach';const g=await parse(cfg.assets[arm]);scene.add(g.scene);let ms=[],chosen={};
 g.scene.traverse(o=>{if(o.isMesh){ms.push(o);const n=g.parser.associations.get(o)?.nodes;const name=g.parser.json.nodes[n]?.name;if(cfg.owners.includes(name))chosen[name]=o;o.frustumCulled=false}});
 if(Object.keys(chosen).length!==cfg.owners.length||Object.values(chosen).some(o=>!o.isSkinnedMesh))throw Error('actual native owner association missing '+Object.keys(chosen));
 const st={actualMeshes:ms.length,nativeOwners:Object.fromEntries(Object.entries(chosen).map(([k,o])=>[k,{rawV:o.geometry.attributes.position.count,rawT:o.geometry.index.count/3}])),clipTracks:Object.fromEntries(g.animations.map(q=>[q.name,q.tracks.length])),actual_scored_clip:clip,readback:[]};
 for(let k=0;k<cfg.roster.length;k++){
  const r=cfg.roster[k],t=arm==='T'?r.source_input_phase:r.time,m=seek(g,clip,t),read={label:r.label,actual_time:t,owners:{}};
  for(const [name,o]of Object.entries(chosen)){
   const x=new Float32Array(bytes(cfg.expected[arm+'_'+name][k]));let max=0,v=new T.Vector3();if(o.geometry.attributes.position.count*3!==x.length)throw Error('actual native row count');
   for(let j=0;j<x.length/3;j++){o.getVertexPosition(j,v);o.localToWorld(v);max=Math.max(max,Math.hypot(v.x-x[j*3],v.y-x[j*3+1],v.z-x[j*3+2]));}
   read.owners[name]={rows:x.length/3,maxMm:max*1000};
  }
  st.readback.push(read);const i=cfg.boardIndices.indexOf(k);
  if(i>=0)for(let mode=0;mode<2;mode++){const row=i*2+mode;ren.setViewport(ai*cell,HH-(row+1)*cell,cell,cell);ren.setScissor(ai*cell,HH-(row+1)*cell,cell,cell);ren.render(scene,cam(mode))}
  m.stopAllAction();
 }
 result.arms[arm]=st;scene.remove(g.scene);ai++;
}
window.RECEIPT=result;document.title='READY';
})().catch(e=>{window.ERROR=String(e.stack||e);console.error(e);document.title='FAILED'});
