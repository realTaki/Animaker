import * as T from 'three';import {GLTFLoader} from 'three/examples/jsm/loaders/GLTFLoader.js';
const cfg=window.CFG,loader=new GLTFLoader(),cell=300,W=3*cell,H=4*cell,scene=new T.Scene();
scene.background=new T.Color(0xf2efec);scene.add(new T.HemisphereLight(0xffffff,0x9fa0a8,1.4));let sun=new T.DirectionalLight(0xfff8ee,1.8);sun.position.set(-2,3,4);scene.add(sun);const ren=new T.WebGLRenderer({antialias:true,preserveDrawingBuffer:true});ren.setSize(W,H);ren.setScissorTest(true);ren.outputColorSpace=T.SRGBColorSpace;ren.toneMapping=T.NoToneMapping;document.body.style.margin=0;document.body.appendChild(ren.domElement);
const buf=s=>Uint8Array.from(atob(s),c=>c.charCodeAt(0)).buffer,parse=s=>new Promise((a,b)=>loader.parse(buf(s),'',a,b));
function seek(g,clip,t){let m=null;if(clip){m=new T.AnimationMixer(g.scene);let a=m.clipAction(g.animations.find(q=>q.name===clip));a.setLoop(T.LoopOnce,1);a.clampWhenFinished=true;a.play();m.setTime(t);}g.scene.updateMatrixWorld(true);g.scene.traverse(o=>{if(o.isSkinnedMesh)o.skeleton.update()});return m}
function cam(yaw){let a=yaw*Math.PI/180,n=new T.Vector3(Math.sin(a),0,Math.cos(a)),s=cfg.span/2,c=new T.OrthographicCamera(-s,s,s,-s,.001,10),target=new T.Vector3(...cfg.center);c.position.copy(target).addScaledVector(n,3);c.lookAt(target);return c;}
function meshes(g){let m=new Map();g.scene.traverse(o=>{if(o.isMesh){let a=g.parser.associations.get(o);if(a?.meshes!==undefined)m.set(a.meshes,o)}});return m}
(async()=>{let result={three:T.REVISION,arms:{},staticSourceSnapshots:{}};
for(const arm of ['A','B']){
 const g=await parse(cfg.assets[arm]),by=meshes(g);scene.add(g.scene);let st={nativeMeshes:by.size,sourceNativeClipTracks:Object.fromEntries(g.animations.map(c=>[c.name,c.tracks.length])),owners:{},readback:[]};
 for(const [nm,mi]of Object.entries(cfg.meshes)){let o=by.get(mi);if(!o?.isSkinnedMesh)throw Error('missing native mesh '+nm);st.owners[nm]={vertices:o.geometry.attributes.position.count,triangles:o.geometry.index.count/3,attributes:Object.keys(o.geometry.attributes)};}
 for(const r of cfg.states){let m=seek(g,r.clip,r.time),max=0,count=0,details={};for(const [nm,x]of Object.entries(r.expected[arm])){
  let o=by.get(cfg.meshes[nm]),v=new T.Vector3(),z=new Float32Array(buf(x.P)),maxerr=0;
  for(let j=0;j<x.ids.length;j++){o.getVertexPosition(x.ids[j],v);o.localToWorld(v);maxerr=Math.max(maxerr,Math.hypot(v.x-z[3*j],v.y-z[3*j+1],v.z-z[3*j+2])*1000)}
  max=Math.max(max,maxerr);count+=x.ids.length;details[nm]={rows:x.ids.length,maxMm:maxerr}
 }st.readback.push({clip:r.clip,time:r.time,kind:r.kind,allRows:count,maxMm:max,owners:details});if(m)m.stopAllAction();}
 for(let j=0;j<cfg.board.length;j++){let r=cfg.board[j],m=seek(g,r.clip,r.time);for(let k=0;k<2;k++){let row=2*j+k,col=arm==='A'?1:2;ren.setViewport(col*cell,H-(row+1)*cell,cell,cell);ren.setScissor(col*cell,H-(row+1)*cell,cell,cell);ren.render(scene,cam(k*90));}m.stopAllAction();}
 result.arms[arm]=st;scene.remove(g.scene);
}
for(let j=0;j<cfg.board.length;j++){let r=cfg.board[j],g=await parse(r.static),by=meshes(g);scene.add(g.scene);g.scene.updateMatrixWorld(true);result.staticSourceSnapshots[r.name]={actualNativeMeshes:by.size,sourceType:'static full8 independent source posed geometry P/N; no live full8 claim'};
for(let k=0;k<2;k++){let row=2*j+k;ren.setViewport(0,H-(row+1)*cell,cell,cell);ren.setScissor(0,H-(row+1)*cell,cell,cell);ren.render(scene,cam(k*90));}scene.remove(g.scene)}
window.RECEIPT=result;document.title='READY'
})().catch(e=>{window.ERROR=String(e.stack||e);console.error(e);document.title='FAILED'});
