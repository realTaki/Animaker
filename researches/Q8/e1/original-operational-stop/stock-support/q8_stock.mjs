// Local ordinary standard glTF stock readback on immutable original source role.
// Source uses actual author clip; A/B use predicted semantic direct controls.
import * as T from 'three';
import {GLTFLoader} from 'three/examples/jsm/loaders/GLTFLoader.js';
const cfg=window.CFG, size=320, loader=new GLTFLoader(), ren=new T.WebGLRenderer({antialias:false,preserveDrawingBuffer:true});
ren.setPixelRatio(1);ren.setSize(size,size);ren.outputColorSpace=T.SRGBColorSpace;ren.toneMapping=T.NoToneMapping;
document.body.style.margin=0;document.body.appendChild(ren.domElement);
const scene=new T.Scene();scene.background=new T.Color(0xe7e6e4);scene.add(new T.HemisphereLight(0xffffff,0xa5a4ad,1.6));
let sun=new T.DirectionalLight(0xfff8ee,1.6);sun.position.set(-2,3,4);scene.add(sun);
const gl=ren.getContext(),buf=s=>Uint8Array.from(atob(s),c=>c.charCodeAt(0)).buffer;
const parse=b=>new Promise((ok,no)=>loader.parse(b,'',ok,no));
const sha=async a=>Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',a.buffer.slice(a.byteOffset,a.byteOffset+a.byteLength))),x=>x.toString(16).padStart(2,'0')).join('');
function camera(yaw){let a=yaw*Math.PI/180,n=new T.Vector3(Math.sin(a),0,Math.cos(a)),s=cfg.span/2,t=new T.Vector3(...cfg.center),c=new T.OrthographicCamera(-s,s,s,-s,.001,20);c.position.copy(t).addScaledVector(n,3);c.lookAt(t);return c}
(async()=>{
 let t0=performance.now(),g=await parse(buf(cfg.asset));scene.add(g.scene);let by=new Map(),rest=new Map();
 g.scene.traverse(o=>{if(o.isMesh){let a=g.parser.associations.get(o);if(a?.meshes!==undefined)by.set(a.meshes,o);if(o.morphTargetInfluences)rest.set(o,o.morphTargetInfluences.slice());o.frustumCulled=false}});
 let receipt={three:T.REVISION,sourceMeshCount:by.size,actualClipRoster:g.animations.map(x=>x.name),states:[],boards:[]};
 let v=new T.Vector3();
 for(const s of cfg.states){
  for(const[o,r]of rest)o.morphTargetInfluences.splice(0,r.length,...r);
  let mix=null;
  if(s.clip){let c=g.animations.find(x=>x.name===s.clip);if(!c)throw Error('missing original clip');mix=new T.AnimationMixer(g.scene);let a=mix.clipAction(c);a.setLoop(T.LoopOnce,1);a.clampWhenFinished=true;a.play();mix.setTime(s.time)}
  for(const[o]of rest)for(const[n,w]of Object.entries(s.morphs||{})){let i=o.morphTargetDictionary?.[n];if(i!==undefined)o.morphTargetInfluences[i]=w}
  g.scene.updateMatrixWorld(true);g.scene.traverse(o=>{if(o.isSkinnedMesh)o.skeleton.update()});
  let maxCPU=0,count=0;
  for(const m of cfg.meshes){let o=by.get(m.mesh);if(!o||o.geometry.attributes.position.count!==m.vertexCount||o.geometry.index.count/3!==m.triangleCount)throw Error('native mesh identity');let p=new Float32Array(buf(s.expected[m.mesh]));for(let j=0;j<m.ids.length;j++){o.getVertexPosition(m.ids[j],v);o.localToWorld(v);maxCPU=Math.max(maxCPU,Math.hypot(v.x-p[j*3],v.y-p[j*3+1],v.z-p[j*3+2])*1000);count++}}
  let row={id:s.id,arm:s.arm,nativeRows:count,actualCpuReferenceMaxMm:maxCPU,renders:[]};
  for(const yaw of s.renderYaws){ren.render(scene,camera(yaw));gl.finish();let pix=new Uint8Array(size*size*4);gl.readPixels(0,0,size,size,gl.RGBA,gl.UNSIGNED_BYTE,pix);row.renders.push({yaw,rgbaSHA:await sha(pix)});if(s.board&&yaw===-35)receipt.boards.push({id:s.id,arm:s.arm,label:s.label,yaw,png:ren.domElement.toDataURL('image/png').split(',')[1]})}
  receipt.states.push(row);if(mix)mix.stopAllAction();window.PROGRESS=receipt.states.length;
  // Yield browser implementation without measuring model-specific work through sleep.
  await new Promise(ok=>setTimeout(ok,0));
 }
 receipt.wallMs=performance.now()-t0;window.RECEIPT=receipt;document.title='READY';
})().catch(e=>{window.ERROR=String(e.stack||e);document.title='FAILED'});
