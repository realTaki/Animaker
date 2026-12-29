import * as T from 'three';import {GLTFLoader} from 'three/examples/jsm/loaders/GLTFLoader.js';
const cfg=window.CFG,loader=new GLTFLoader(),cell=320,W=4*cell,H=3*cell;
const scene=new T.Scene();scene.background=new T.Color(0xe9e6e2);scene.add(new T.HemisphereLight(0xffffff,0xa0a0a9,1.45));let sun=new T.DirectionalLight(0xfff8ee,2.0);sun.position.set(-2,4,3);scene.add(sun);
const ren=new T.WebGLRenderer({antialias:true,preserveDrawingBuffer:true});ren.setSize(W,H);ren.setScissorTest(true);ren.outputColorSpace=T.SRGBColorSpace;ren.toneMapping=T.NoToneMapping;document.body.style.margin=0;document.body.appendChild(ren.domElement);
const bytes=s=>Uint8Array.from(atob(s),c=>c.charCodeAt(0)).buffer,parse=s=>new Promise((ok,no)=>loader.parse(bytes(s),'',ok,no));
function seek(g,clip,t){let m=new T.AnimationMixer(g.scene),a=m.clipAction(g.animations.find(q=>q.name===clip));a.setLoop(T.LoopOnce,1);a.clampWhenFinished=true;a.play();m.setTime(t);g.scene.updateMatrixWorld(true);g.scene.traverse(o=>{if(o.isSkinnedMesh)o.skeleton.update()});return m;}
function cam(r,k){let center=new T.Vector3(...r.center),direction=new T.Vector3(...r.directions[k]),up=new T.Vector3(...r.up),s=.095,c=new T.OrthographicCamera(-s,s,s,-s,.001,10);c.up.copy(up);c.position.copy(center).addScaledVector(direction,.8);c.lookAt(center);return c;}
(async()=>{let result={three:T.REVISION,assets:{},stockActualFrames:cfg.boardFrames.map(r=>[r.clip,r.time])};
for(const [arm,enc]of Object.entries(cfg.assets)){
 const g=await parse(enc);scene.add(g.scene);let torso=null,ms=[];
 g.scene.traverse(o=>{if(o.isMesh){ms.push(o);let a=g.parser.associations.get(o);if(a?.meshes===cfg.torsoMesh)torso=o}});
 if(!torso?.isSkinnedMesh)throw Error('actual torso mesh association missing');
 const st={meshCount:ms.length,vertices:torso.geometry.attributes.position.count,triangles:torso.geometry.index.count/3,attributes:Object.keys(torso.geometry.attributes),morphCount:torso.morphTargetInfluences?.length||0,clipTracks:Object.fromEntries(g.animations.map(q=>[q.name,q.tracks.length])),readback:[]};
 if(arm==='B'){
  for(const r of cfg.readback){
   const m=seek(g,r.clip,r.time),x=new Float32Array(bytes(r.expected));let max=0,v=new T.Vector3();
   for(let k=0;k<cfg.ids.length;k++){torso.getVertexPosition(cfg.ids[k],v);torso.localToWorld(v);max=Math.max(max,Math.hypot(v.x-x[k*3],v.y-x[k*3+1],v.z-x[k*3+2]));}
   st.readback.push({clip:r.clip,time:r.time,kind:r.kind,rows:cfg.ids.length,maxMm:max*1000});m.stopAllAction();
  }
 }
 for(let row=0;row<cfg.boardFrames.length;row++){
  let r=cfg.boardFrames[row],m=seek(g,r.clip,r.time);
  for(let k=0;k<2;k++){
   let col=k*2+(arm==='B'?1:0);ren.setViewport(col*cell,H-(row+1)*cell,cell,cell);ren.setScissor(col*cell,H-(row+1)*cell,cell,cell);ren.render(scene,cam(r,k));
  }
  m.stopAllAction();
 }
 result.assets[arm]=st;scene.remove(g.scene);
}
result.webgl={layerLimit:ren.getContext().getParameter(ren.getContext().MAX_ARRAY_TEXTURE_LAYERS),textureLimit:ren.getContext().getParameter(ren.getContext().MAX_TEXTURE_SIZE)};window.RECEIPT=result;document.title='READY'
})().catch(e=>{window.ERROR=String(e.stack||e);console.error(e);document.title='FAILED'});
