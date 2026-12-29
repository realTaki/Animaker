import * as T from 'three';import {GLTFLoader} from 'three/examples/jsm/loaders/GLTFLoader.js';
const cfg=window.CFG,loader=new GLTFLoader(),cell=320,WW=cell*4,HH=cell*4;
const scene=new T.Scene();scene.background=new T.Color(0xeeece8);scene.add(new T.HemisphereLight(0xffffff,0x90909c,1.5));let sun=new T.DirectionalLight(0xfff8ef,2.0);sun.position.set(-3,5,4);scene.add(sun);
const ren=new T.WebGLRenderer({antialias:true,preserveDrawingBuffer:true});ren.setSize(WW,HH);ren.setScissorTest(true);ren.outputColorSpace=T.SRGBColorSpace;ren.toneMapping=T.NoToneMapping;document.body.style.margin=0;document.body.appendChild(ren.domElement);
const bytes=s=>{let raw=atob(s),d=new Uint8Array(raw.length);for(let i=0;i<raw.length;i++)d[i]=raw.charCodeAt(i);return d.buffer},parse=s=>new Promise((ok,no)=>loader.parse(bytes(s),'',ok,no));
function seek(g,clip,t){let m=new T.AnimationMixer(g.scene);const c=g.animations.find(q=>q.name===clip);let a=m.clipAction(c);a.setLoop(T.LoopOnce,1);a.clampWhenFinished=true;a.play();m.setTime(t);g.scene.updateMatrixWorld(true);g.scene.traverse(o=>{if(o.isSkinnedMesh)o.skeleton.update()});return m;}
function cam(mode){const center=mode===0?new T.Vector3(0,.80,.02):new T.Vector3(0,.42,.02),span=mode===0?1.90:1.12,d=mode===0?new T.Vector3(.15,.025,1):new T.Vector3(-1,.03,.06),s=span/2,c=new T.OrthographicCamera(-s,s,s,-s,.001,8);c.position.copy(center).addScaledVector(d.normalize(),3);c.lookAt(center);return c;}
(async()=>{let result={three:T.REVISION,arms:{},scope:'actual native source-derived authored Walk/Run transition clips, real glTF source model full34 owners, all full actual Legs raw vertices live readback and actual ordinary fixed view at four midpoint states'};let ai=0;
for(const arm of ['A','B']){
 const g=await parse(cfg.assets[arm]);scene.add(g.scene);let ms=[],leg=null;g.scene.traverse(o=>{if(o.isMesh){ms.push(o);if(o.name==='Legs')leg=o;o.frustumCulled=false}});
 if(!leg?.isSkinnedMesh)throw Error('actual native leg missing');
 const st={actualMeshes:ms.length,rawLegV:leg.geometry.attributes.position.count,rawLegT:leg.geometry.index.count/3,clipTracks:Object.fromEntries(g.animations.map(q=>[q.name,q.tracks.length])),readback:[]};
 for(let k=0;k<cfg.roster.length;k++){
  const r=cfg.roster[k],m=seek(g,r.clip,r.time),x=new Float32Array(bytes(cfg.expected[arm][k]));let max=0,v=new T.Vector3();
  if(leg.geometry.attributes.position.count*3!==x.length)throw Error('native leg row count');
  for(let j=0;j<x.length/3;j++){leg.getVertexPosition(j,v);leg.localToWorld(v);max=Math.max(max,Math.hypot(v.x-x[j*3],v.y-x[j*3+1],v.z-x[j*3+2]));}
  st.readback.push({label:r.label,actual_clip:r.clip,actual_time:r.time,rows:x.length/3,maxMm:max*1000});
  if(k%3===1)for(let mode=0;mode<2;mode++){const col=ai+2*mode,row=r.start_index;ren.setViewport(col*cell,HH-(row+1)*cell,cell,cell);ren.setScissor(col*cell,HH-(row+1)*cell,cell,cell);ren.render(scene,cam(mode))}
  m.stopAllAction();
 }
 result.arms[arm]=st;scene.remove(g.scene);ai++;
}
window.RECEIPT=result;document.title='READY';
})().catch(e=>{window.ERROR=String(e.stack||e);console.error(e);document.title='FAILED'});
