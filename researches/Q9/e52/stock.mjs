import * as T from 'three';import {GLTFLoader} from 'three/examples/jsm/loaders/GLTFLoader.js';
const cfg=window.CFG,loader=new GLTFLoader(),cell=256,WW=6*cell,HH=6*cell;
const scene=new T.Scene();scene.background=new T.Color(0xeeece8);scene.add(new T.HemisphereLight(0xffffff,0x90909c,1.5));let sun=new T.DirectionalLight(0xfff8ef,2.0);sun.position.set(-3,5,4);scene.add(sun);
const ren=new T.WebGLRenderer({antialias:true,preserveDrawingBuffer:true});ren.setSize(WW,HH);ren.setScissorTest(true);ren.outputColorSpace=T.SRGBColorSpace;ren.toneMapping=T.NoToneMapping;document.body.style.margin=0;document.body.appendChild(ren.domElement);
const bytes=s=>Uint8Array.from(atob(s),c=>c.charCodeAt(0)).buffer,parse=s=>new Promise((ok,no)=>loader.parse(bytes(s),'',ok,no));
function seek(g,c,t){let m=null;if(c){m=new T.AnimationMixer(g.scene);let a=m.clipAction(g.animations.find(q=>q.name===c));a.setLoop(T.LoopOnce,1);a.clampWhenFinished=true;a.play();m.setTime(t)}g.scene.updateMatrixWorld(true);g.scene.traverse(o=>{if(o.isSkinnedMesh)o.skeleton.update()});return m;}
function cam(r,j){let center=new T.Vector3(...r.center),d=j===0?new T.Vector3(0,0,1):new T.Vector3(0,-1,0),s=r.span/2,c=new T.OrthographicCamera(-s,s,s,-s,.001,5);c.up.set(1,0,0);c.position.copy(center).addScaledVector(d,2);c.lookAt(center);return c}
(async()=>{let result={three:T.REVISION,arms:{},boardFrames:cfg.boardIndices.map(k=>cfg.cameras[k].label),scope:'actual source standard native prior diagnostic color (body/inner/sleeve only, source six-influence jacket omitted) and separate actual full sleeve wire'};let ai=0;
for(const [arm,enc]of Object.entries(cfg.assets)){
 const g=await parse(enc);scene.add(g.scene);let leg=null,ms=[],mat=new Map(),vis=new Map();
 g.scene.traverse(o=>{if(o.isMesh){ms.push(o);if(o.name==='C_armcover')leg=o;mat.set(o,o.material);vis.set(o,o.visible);o.frustumCulled=false}});
 if(!leg?.isSkinnedMesh)leg=ms.find(o=>g.parser.associations.get(o)?.nodes===109);
 if(!leg?.isSkinnedMesh)throw Error('actual sleeve association missing');
 const st={actualMeshes:ms.length,rawSleeveV:leg.geometry.attributes.position.count,rawSleeveT:leg.geometry.index.count/3,attributes:Object.keys(leg.geometry.attributes),clipTracks:Object.fromEntries(g.animations.map(q=>[q.name,q.tracks.length])),readback:[]};
 const gray=new T.MeshStandardMaterial({color:0x63798c,roughness:1,side:T.DoubleSide,wireframe:true});
 for(let k=0;k<cfg.cameras.length;k++){
   const r=cfg.cameras[k],m=seek(g,r.clip,r.time),x=new Float32Array(bytes(cfg.expected[arm][k]));let max=0,v=new T.Vector3();
   if(leg.geometry.attributes.position.count*3!==x.length)throw Error('native row count');
   for(let j=0;j<x.length/3;j++){leg.getVertexPosition(j,v);leg.localToWorld(v);max=Math.max(max,Math.hypot(v.x-x[j*3],v.y-x[j*3+1],v.z-x[j*3+2]));}
   st.readback.push({label:r.label,clip:r.clip,time:r.time,rows:x.length/3,maxMm:max*1000});
   const i=cfg.boardIndices.indexOf(k);
   if(i>=0){
    for(let mode=0;mode<2;mode++){
     for(let o of ms){o.visible=mode===0?vis.get(o):o===leg;o.material=mode===0?mat.get(o):(o===leg?gray:mat.get(o))}
     for(let view=0;view<2;view++){const col=ai+mode*3,row=i*2+view;ren.setViewport(col*cell,HH-(row+1)*cell,cell,cell);ren.setScissor(col*cell,HH-(row+1)*cell,cell,cell);ren.render(scene,cam(r,view))}
    }
   }
   for(let o of ms){o.material=mat.get(o);o.visible=vis.get(o)}
   if(m)m.stopAllAction();
 }
 gray.dispose();result.arms[arm]=st;scene.remove(g.scene);ai++;
}
window.RECEIPT=result;document.title='READY'
})().catch(e=>{window.ERROR=String(e.stack||e);console.error(e);document.title='FAILED'});
