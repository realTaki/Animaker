import * as T from 'three';
import {GLTFLoader} from 'three/examples/jsm/loaders/GLTFLoader.js';
import {AnimatedSkinBounds} from './animated-bounds.mjs';
const cfg=window.CFG,W=cfg.W,H=cfg.H;
const board=document.createElement('canvas');board.width=4*W;board.height=cfg.cases.length*H;const bc=board.getContext('2d');document.body.style.margin='0';document.body.appendChild(board);
const renderer=new T.WebGLRenderer({antialias:true,preserveDrawingBuffer:true,alpha:false});renderer.setPixelRatio(1);renderer.outputColorSpace=T.SRGBColorSpace;renderer.toneMapping=T.NoToneMapping;renderer.setSize(W,H,false);
const gl=renderer.getContext(),extra=gl.getExtension('WEBGL_debug_renderer_info');
const scene=new T.Scene();scene.background=new T.Color(0xf7f4ee);scene.add(new T.HemisphereLight(0xffffff,0xa4a4b1,1.55));const light=new T.DirectionalLight(0xfff8ee,2);scene.add(light);scene.add(light.target);
const loader=new GLTFLoader();const load=b=>new Promise((a,j)=>loader.parse(Uint8Array.from(atob(b),c=>c.charCodeAt(0)).buffer,'',a,j));
const pause=()=>new Promise(res=>setTimeout(res,0));
const sha=async a=>[...new Uint8Array(await crypto.subtle.digest('SHA-256',a.buffer))].map(v=>v.toString(16).padStart(2,'0')).join('');
function compare(x,y){let diff=0,missing=0,extra=0,max=0,ss=0;for(let i=0;i<x.length;i+=4){let changed=false;for(let j=0;j<4;j++){let d=Math.abs(x[i+j]-y[i+j]);changed||=d!==0;max=Math.max(max,d);ss+=d}diff+=changed;let fx=Math.max(Math.abs(x[i]-247),Math.abs(x[i+1]-244),Math.abs(x[i+2]-238))>2,fy=Math.max(Math.abs(y[i]-247),Math.abs(y[i+1]-244),Math.abs(y[i+2]-238))>2;missing+=(!fx&&fy);extra+=(fx&&!fy);}
 return {differentPixels:diff,missingReferenceForeground:missing,extraForeground:extra,maxChannelDelta:max,MAE: ss/x.length}}
function setup(g){
 const list=[],rest=new Map(),nodes=new Map();g.scene.traverse(o=>{let id=g.parser.associations.get(o)?.nodes;if(id!==undefined)nodes.set(id,o);if(o.isSkinnedMesh)list.push({id:id??-1,m:o});rest.set(o,[o.position.clone(),o.quaternion.clone(),o.scale.clone(),o.morphTargetInfluences?.slice()])});
 list.sort((a,b)=>a.id-b.id||a.m.name.localeCompare(b.m.name));
 const byName=n=>g.scene.getObjectByName(n);
 function apply(c){
  for(let [o,[p,q,s,m]]of rest){o.position.copy(p);o.quaternion.copy(q);o.scale.copy(s);if(m)o.morphTargetInfluences.splice(0,m.length,...m)}
  const mix=new T.AnimationMixer(g.scene);const an=g.animations.find(a=>a.name===c.clip);if(!an)throw Error('unknown clip '+c.clip);mix.clipAction(an).setLoop(T.LoopOnce,1).play();mix.setTime(c.time);
  scene.updateMatrixWorld(true);for(const {m} of list)m.skeleton.update();
  let node=byName(c.anchor);if(!node)throw Error('unknown camera anchor '+c.anchor);
  const a=node.getWorldPosition(new T.Vector3()),t=a.clone().add(new T.Vector3(...c.offset)),z=c.yaw*Math.PI/180,pi=c.pitch*Math.PI/180,d=new T.Vector3(Math.sin(z)*Math.cos(pi),Math.sin(pi),Math.cos(z)*Math.cos(pi)),right=new T.Vector3(Math.cos(z),0,-Math.sin(z)),up=new T.Vector3().crossVectors(d,right),s=c.span/2,camera=new T.OrthographicCamera(-s,s,s,-s,.001,20);
  camera.up.copy(up);camera.position.copy(t).addScaledVector(d,3);camera.lookAt(t);camera.updateMatrixWorld(true);light.position.copy(t).add(new T.Vector3(-.8,1.5,2));light.target.position.copy(t);light.target.updateMatrixWorld(true);return {mix,camera,anchor:a.toArray()}
 }
 const start=performance.now();for(let z of list){z.cache=new AnimatedSkinBounds(z.m)}const prepareMs=performance.now()-start;
 const meta={nativeSkinnedMeshes:list.length,nativeV:list.reduce((a,z)=>a+z.m.geometry.attributes.position.count,0),nativeT:list.reduce((a,z)=>a+z.m.geometry.index.count/3,0),actualDValidCaches:list.filter(z=>z.cache.valid).length,actualDJointBoxes:list.reduce((a,z)=>a+z.cache.records.length,0),actualDPrepareMs:prepareMs,actualDWeightSumRange:[Math.min(...list.map(z=>z.cache.smin)),Math.max(...list.map(z=>z.cache.smax))],actualRoles:list.map(z=>({id:z.id,name:z.m.name,V:z.m.geometry.attributes.position.count,T:z.m.geometry.index.count/3,morphCount:z.m.morphTargetInfluences?.length??0,boxes:z.cache.records.length,valid:z.cache.valid,reason:z.cache.reason}))};
 function reset(arm){for(const {m}of list){m.frustumCulled=arm!=='B';m.boundingSphere=null}}
 function bounds(arm){
  let modes={},numMorph=0;for(let {m,cache} of list){if(m.morphTargetInfluences?.some(x=>x!==0))numMorph++;if(arm==='C')m.computeBoundingSphere();if(arm==='D'){let z=cache.update(),k=z.reason??z.mode;modes[k]=(modes[k]??0)+1}}
  return {modes,numMorph}
 }
 async function digest(arm){
  let count=0,outside=0,maxOutside=0,validSphere=0,vec=new T.Vector3();let arr=new Float32Array(meta.nativeV*3),at=0;
  for(let {m}of list){const b=m.boundingSphere;if(b)validSphere++;
   for(let j=0;j<m.geometry.attributes.position.count;j++){m.getVertexPosition(j,vec);if(!Number.isFinite(vec.x+vec.y+vec.z))throw Error('nonfinite actual posed native vertex '+m.name);
    if(b&&arm!=='B'){let d=vec.distanceTo(b.center)-b.radius;maxOutside=Math.max(maxOutside,d);outside+=d>1e-6}
    vec.applyMatrix4(m.matrixWorld);arr[at++]=vec.x;arr[at++]=vec.y;arr[at++]=vec.z;count++;
   }
  }
  return {actualPoseWorldFloat32SHA256:await sha(arr),actualV:count,actualSphereMeshes:validSphere,actualOutsideSphereVertices:outside,actualMaxOutsideSphereM:maxOutside}
 }
 async function frame(arm,c,quality){
  const tm=performance.now();let p=apply(c);const t1=performance.now();let b=bounds(arm);const t2=performance.now();renderer.render(scene,p.camera);gl.finish();const t3=performance.now();
  const row={case:c.id,arm,time:c.time,anchor:p.anchor,poseMs:t1-tm,boundUpdateMs:t2-t1,renderMs:t3-t2,totalMs:t3-tm,drawCalls:renderer.info.render.calls,drawTriangles:renderer.info.render.triangles,boundModes:b.modes,activeMorphMeshes:b.numMorph};
  let pixels;
  if(quality){pixels=new Uint8Array(W*H*4);gl.readPixels(0,0,W,H,gl.RGBA,gl.UNSIGNED_BYTE,pixels);row.actualRGBAPixelSHA256=await sha(pixels);const ci=cfg.cases.findIndex(z=>z.id===c.id);bc.drawImage(renderer.domElement,'ABCD'.indexOf(arm)*W,ci*H);row.actualPoseBounds=await digest(arm)}
  p.mix.stopAllAction();
  return {row,pixels}
 }
 return {meta,reset,frame}
}
(async()=>{
 let roles={};for(const [role,b]of Object.entries(cfg.assets)){
  const g=await load(b);scene.add(g.scene);scene.updateMatrixWorld(true);g.scene.traverse(o=>{if(o.isSkinnedMesh)o.skeleton.update()});
  const z=setup(g);const cases=cfg.cases.filter(c=>c.role===role);let quality={},timed=[],ref={};roles[role]={native:z.meta,quality,timed};
  for(const arm of cfg.qualityOrder){
   z.reset(arm);quality[arm]=[];
   for(const c of cases){const a=await z.frame(arm,c,true);if(arm==='B')ref[c.id]=a.pixels;else a.row.vsNoCull=compare(a.pixels,ref[c.id]);quality[arm].push(a.row);window.PROGRESS=role+' quality '+arm+' '+c.id;await pause()}
  }
  for(let rep=0;rep<cfg.timedOrders.length;rep++){
   let rows={repeat:rep,order:cfg.timedOrders[rep],arms:{}};
   for(const arm of cfg.timedOrders[rep]){z.reset(arm);rows.arms[arm]=[];for(const c of cases){let a=await z.frame(arm,c,false);rows.arms[arm].push(a.row);window.PROGRESS=role+' timing '+rep+' '+arm+' '+c.id;await pause()}}
   timed.push(rows)
  }
  scene.remove(g.scene)
  // preserve renderer caches where possible; free private loaded model textures/buffers now.
  g.scene.traverse(o=>{if(o.geometry)o.geometry.dispose();const mats=Array.isArray(o.material)?o.material:[o.material];for(const m of mats||[]){if(!m)continue;for(const v of Object.values(m))if(v?.isTexture)v.dispose();m.dispose?.()}})
  await pause()
 }
 window.RECEIPT={backend:'Three r'+T.REVISION+' WebGLRenderer SwiftShader native GLTFLoader',webGL:{renderer:gl.getParameter(gl.RENDERER),vendor:gl.getParameter(gl.VENDOR),unmaskedRenderer:extra?gl.getParameter(extra.UNMASKED_RENDERER_WEBGL):null},roles,capture:[board.width,board.height]};
 document.title='READY'
})().catch(e=>{window.RECEIPT={error:String(e),stack:e.stack,progress:window.PROGRESS};document.title='FAILED';console.error(e)});
