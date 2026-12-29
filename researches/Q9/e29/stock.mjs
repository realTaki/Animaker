import * as T from 'three';
import {GLTFLoader} from 'three/examples/jsm/loaders/GLTFLoader.js';
const cfg=window.CFG,loader=new GLTFLoader(),cell=300,W=4*cell,H=6*cell;
const scene=new T.Scene();scene.background=new T.Color(0xeae7e1);scene.add(new T.HemisphereLight(0xffffff,0xa0a0b1,1.3));const sun=new T.DirectionalLight(0xfff8ee,2.0);sun.position.set(-2,4,3);scene.add(sun);
const ren=new T.WebGLRenderer({antialias:true,preserveDrawingBuffer:true});ren.setSize(W,H);ren.setScissorTest(true);ren.outputColorSpace=T.SRGBColorSpace;ren.toneMapping=T.NoToneMapping;document.body.style.margin=0;document.body.appendChild(ren.domElement);
const bytes=s=>Uint8Array.from(atob(s),c=>c.charCodeAt(0)).buffer,parse=s=>new Promise((ok,no)=>loader.parse(bytes(s),'',ok,no));
const target=new T.Vector3(...cfg.center),err={},readback={};const result={three:T.REVISION,assets:{},fixedCamera:{center:cfg.center,span:cfg.span}};
function seek(g,mix,act,frame){act.reset().setLoop(T.LoopOnce,1);act.clampWhenFinished=true;act.play();mix.setTime(frame/30);g.scene.updateMatrixWorld(true);g.scene.traverse(o=>{if(o.isSkinnedMesh)o.skeleton.update()});}
function camera(yaw){let a=yaw*Math.PI/180,n=new T.Vector3(Math.sin(a),0,Math.cos(a)),s=cfg.span/2,c=new T.OrthographicCamera(-s,s,s,-s,.001,20);c.position.copy(target).addScaledVector(n,3);c.lookAt(target);c.updateMatrixWorld(true);return c;}
(async()=>{
 for(const [arm,encoded]of Object.entries(cfg.assets)){
  const g=await parse(encoded);scene.add(g.scene);const clip=g.animations.find(x=>x.name===cfg.clip);if(!clip)throw Error('missing exact clip');const mix=new T.AnimationMixer(g.scene),act=mix.clipAction(clip),meshes=new Map();
  g.scene.traverse(o=>{const z=g.parser.associations.get(o);if(o.isMesh&&z?.meshes!==undefined)meshes.set(z.meshes,o)});
  const parts={};for(const [name,mi]of Object.entries(cfg.meshes)){let o=meshes.get(mi);if(!o)throw Error('owner not mapped '+name+' '+mi);parts[name]=o}
  const native={clipTracks:clip.tracks.length,clipDuration:clip.duration,owners:Object.keys(parts).length,allNativeMeshes:meshes.size,frameReadback:{}};
  if(arm==='B'){
   let v=new T.Vector3();
   for(const fr of cfg.readFrames){seek(g,mix,act,fr);let stat={};for(const [nm,o]of Object.entries(parts)){let expected=new Float32Array(bytes(cfg.expected[fr][nm])),P=o.geometry.attributes.position;let max=0;
    if(expected.length!==P.count*3)throw Error('expected row mismatch');
    for(let k=0;k<P.count;k++){o.getVertexPosition(k,v);o.localToWorld(v);let eps=Math.hypot(v.x-expected[3*k],v.y-expected[3*k+1],v.z-expected[3*k+2]);max=Math.max(max,eps)}
    stat[nm]={allRows:P.count,maxMm:1000*max,morphCount:o.morphTargetInfluences?.length||0};
   }native.frameReadback[fr]=stat}
  }
  for(let j=0;j<cfg.boardFrames.length;j++){
   seek(g,mix,act,cfg.boardFrames[j]);
   for(let k=0;k<cfg.yaws.length;k++){
    let row=2*j+(arm==='B'?1:0);ren.setViewport(k*cell,H-(row+1)*cell,cell,cell);ren.setScissor(k*cell,H-(row+1)*cell,cell,cell);ren.render(scene,camera(cfg.yaws[k]));
   }
  }
  result.assets[arm]=native;scene.remove(g.scene);mix.stopAllAction();
 }
 result.webgl={maxArrayLayers:ren.getContext().getParameter(ren.getContext().MAX_ARRAY_TEXTURE_LAYERS),maxTextureSize:ren.getContext().getParameter(ren.getContext().MAX_TEXTURE_SIZE)};
 window.RECEIPT=result;document.title='READY';
})().catch(e=>{window.ERROR=String(e.stack||e);console.error(e);document.title='FAILED'});
