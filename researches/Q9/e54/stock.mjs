import * as T from 'three';import {GLTFLoader} from 'three/examples/jsm/loaders/GLTFLoader.js';
const cfg=window.CFG,loader=new GLTFLoader(),cell=320,WW=cell*6,HH=cell*3;
const scene=new T.Scene();scene.background=new T.Color(0xeeece8);scene.add(new T.HemisphereLight(0xffffff,0x90909c,1.5));let sun=new T.DirectionalLight(0xfff8ef,2.0);sun.position.set(-3,5,4);scene.add(sun);
const ren=new T.WebGLRenderer({antialias:true,preserveDrawingBuffer:true});ren.setSize(WW,HH);ren.setScissorTest(true);ren.outputColorSpace=T.SRGBColorSpace;ren.toneMapping=T.NoToneMapping;document.body.style.margin=0;document.body.appendChild(ren.domElement);
const bytes=s=>{let raw=atob(s),d=new Uint8Array(raw.length);for(let i=0;i<raw.length;i++)d[i]=raw.charCodeAt(i);return d.buffer},parse=s=>new Promise((ok,no)=>loader.parse(bytes(s),'',ok,no));
function seek(g,t){let m=new T.AnimationMixer(g.scene);const c=g.animations.find(q=>q.name==='Run_Loop');let a=m.clipAction(c);a.setLoop(T.LoopRepeat,Infinity);a.play();m.setTime(t);g.scene.updateMatrixWorld(true);g.scene.traverse(o=>{if(o.isSkinnedMesh)o.skeleton.update()});return {m,a,c};}
function cam(mode){const target=mode===0?new T.Vector3(0,.80,.04):new T.Vector3(-.035,.43,-.015),span=mode===0?1.80:1.08,d=mode===0?new T.Vector3(.20,.06,1):new T.Vector3(-1,.04,.08),s=span/2,c=new T.OrthographicCamera(-s,s,s,-s,.001,8);c.position.copy(target).addScaledVector(d.normalize(),3);c.lookAt(target);return c;}
(async()=>{let result={three:T.REVISION,arms:{},boardFrames:cfg.boardIndices.map(k=>cfg.roster[k].label),scope:'actual ordinary native full source scene in standard Three.js GLTFLoader, actual LoopRepeat native wrap and closest source camera; CPU readback all leg raw vertices'};let ai=0;
for(const [arm,enc]of Object.entries(cfg.assets)){
 const g=await parse(enc);scene.add(g.scene);let leg=null,ms=[],mat=new Map();
 g.scene.traverse(o=>{if(o.isMesh){ms.push(o);mat.set(o,o.material);if(o.name==='Legs')leg=o;o.frustumCulled=false}});
 if(!leg?.isSkinnedMesh)throw Error('actual Legs mesh association missing');
 const st={actualMeshes:ms.length,rawLegV:leg.geometry.attributes.position.count,rawLegT:leg.geometry.index.count/3,clipTracks:Object.fromEntries(g.animations.map(q=>[q.name,q.tracks.length])),readback:[]};
 const clay=new T.MeshStandardMaterial({color:0xc3bfb7,roughness:.95});
 for(let k=0;k<cfg.roster.length;k++){
  const r=cfg.roster[k],{m,a,c}=seek(g,r.wrapped_time),x=new Float32Array(bytes(cfg.expected[arm][k]));let max=0,v=new T.Vector3();
  if(leg.geometry.attributes.position.count*3!==x.length)throw Error('native leg row count');
  for(let j=0;j<x.length/3;j++){leg.getVertexPosition(j,v);leg.localToWorld(v);max=Math.max(max,Math.hypot(v.x-x[j*3],v.y-x[j*3+1],v.z-x[j*3+2]));}
  st.readback.push({label:r.label,native_sample_t:r.time,actual_mixer_input_t:r.wrapped_time,actual_action_wrapped_time:a.time,actual_clip_duration:c.duration,rows:x.length/3,maxMm:max*1000});
  const i=cfg.boardIndices.indexOf(k);
  if(i>=0){for(let mode=0;mode<3;mode++){
   for(const o of ms)o.material=mode===2?clay:mat.get(o);
   const col=ai+2*mode,row=i;ren.setViewport(col*cell,HH-(row+1)*cell,cell,cell);ren.setScissor(col*cell,HH-(row+1)*cell,cell,cell);ren.render(scene,cam(mode));
  }}
  for(const o of ms)o.material=mat.get(o);m.stopAllAction();
 }
 clay.dispose();result.arms[arm]=st;scene.remove(g.scene);ai++;
}
window.RECEIPT=result;document.title='READY';
})().catch(e=>{window.ERROR=String(e.stack||e);console.error(e);document.title='FAILED'});
