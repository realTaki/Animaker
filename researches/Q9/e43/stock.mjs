import * as T from 'three';import {GLTFLoader} from 'three/examples/jsm/loaders/GLTFLoader.js';
const cfg=window.CFG,loader=new GLTFLoader(),cell=256,W=6*cell,H=6*cell;
const scene=new T.Scene();scene.background=new T.Color(0xeceae6);scene.add(new T.HemisphereLight(0xffffff,0x888899,1.5));let sun=new T.DirectionalLight(0xfff7ea,2);sun.position.set(-3,5,4);scene.add(sun);
const ren=new T.WebGLRenderer({antialias:true,preserveDrawingBuffer:true});ren.setSize(W,H);ren.setScissorTest(true);ren.outputColorSpace=T.SRGBColorSpace;ren.toneMapping=T.NoToneMapping;document.body.style.margin=0;document.body.appendChild(ren.domElement);
const bytes=s=>Uint8Array.from(atob(s),c=>c.charCodeAt(0)).buffer,parse=s=>new Promise((ok,no)=>loader.parse(bytes(s),'',ok,no));
function seek(g,c,t){let m=null;if(c){m=new T.AnimationMixer(g.scene);let a=m.clipAction(g.animations.find(q=>q.name===c));a.setLoop(T.LoopOnce,1);a.clampWhenFinished=true;a.play();m.setTime(t)}g.scene.updateMatrixWorld(true);g.scene.traverse(o=>{if(o.isSkinnedMesh)o.skeleton.update()});return m;}
function cam(r,k){let center=new T.Vector3(...r.center),d=new T.Vector3(...r.directions[k]),up=new T.Vector3(...r.up),s=r.span/2,c=new T.OrthographicCamera(-s,s,s,-s,.001,5);c.up.copy(up);c.position.copy(center).addScaledVector(d,.8);c.lookAt(center);return c}
(async()=>{let result={three:T.REVISION,arms:{},boardFrames:cfg.boardIndices.map(k=>cfg.cameras[k].label),scope:'ordinary native Torso and Coat visible only, actual source geometry and bound animation; separate standard clay'};let ai=0;
for(const [arm,enc]of Object.entries(cfg.assets)){
 const g=await parse(enc);scene.add(g.scene);let torso=null,ms=[],mat=new Map();
 g.scene.traverse(o=>{if(o.isMesh){let a=g.parser.associations.get(o);if(a?.meshes===27)torso=o; if([27,29].includes(a?.meshes)){ms.push(o);mat.set(o,o.material);o.frustumCulled=false}else o.visible=false}});
 if(!torso?.isSkinnedMesh)throw Error('actual torso association missing');
 const st={actualMeshCount:ms.length,rawTorsoVertices:torso.geometry.attributes.position.count,rawTorsoTriangles:torso.geometry.index.count/3,attributes:Object.keys(torso.geometry.attributes),clipTracks:Object.fromEntries(g.animations.map(q=>[q.name,q.tracks.length])),readback:[]};
 const gray=new T.MeshStandardMaterial({color:0xbeb7af,roughness:.9,side:T.DoubleSide});
 for(let k=0;k<cfg.cameras.length;k++){
   const r=cfg.cameras[k],m=seek(g,r.clip,r.time),x=new Float32Array(bytes(cfg.expected[arm][k]));let max=0,v=new T.Vector3();
   for(let j=0;j<cfg.ids.length;j++){torso.getVertexPosition(cfg.ids[j],v);torso.localToWorld(v);max=Math.max(max,Math.hypot(v.x-x[j*3],v.y-x[j*3+1],v.z-x[j*3+2]));}
   st.readback.push({label:r.label,clip:r.clip,time:r.time,rows:cfg.ids.length,maxMm:max*1000});
   const i=cfg.boardIndices.indexOf(k);
   if(i>=0){
    for(let mode=0;mode<2;mode++){
     for(let o of ms)o.material=mode===0?mat.get(o):gray;
     for(let view=0;view<2;view++){const col=ai+mode*3,row=i*2+view;ren.setViewport(col*cell,H-(row+1)*cell,cell,cell);ren.setScissor(col*cell,H-(row+1)*cell,cell,cell);ren.render(scene,cam(r,view))}
    }
   }
   for(let o of ms)o.material=mat.get(o);
   if(m)m.stopAllAction();
 }
 gray.dispose();result.arms[arm]=st;scene.remove(g.scene);ai++;
}
window.RECEIPT=result;document.title='READY'
})().catch(e=>{window.ERROR=String(e.stack||e);console.error(e);document.title='FAILED'});
