import * as T from 'three';import {GLTFLoader} from 'three/examples/jsm/loaders/GLTFLoader.js';
const cfg=window.CFG,loader=new GLTFLoader(),buf=s=>Uint8Array.from(atob(s),c=>c.charCodeAt(0)).buffer;
(async()=>{let g=await new Promise((ok,no)=>loader.parse(buf(cfg.asset),'',ok,no));let mix=new T.AnimationMixer(g.scene);let clip=g.animations.find(q=>q.name===cfg.clip);mix.clipAction(clip).play();mix.setTime(cfg.time);g.scene.updateMatrixWorld(true);let by=new Map();g.scene.traverse(o=>{if(o.isSkinnedMesh){o.skeleton.update();let q=g.parser.associations.get(o);if(q?.meshes!==undefined)by.set(q.meshes,o)}});
let result={three:T.REVISION,sourceClip:cfg.clip,sourceTime:cfg.time,parts:{}};
for(const [name,x]of Object.entries(cfg.parts)){
 const o=by.get(x.mesh);if(!o)throw Error('missing native owner '+name);const F=new Float32Array(buf(x.full)),A=new Float32Array(buf(x.first4));let v=new T.Vector3(),errorsF=[],errorsA=[],firstWeightSumMaxDifference=0;
 for(let k=0;k<x.ids.length;k++){let id=x.ids[k];o.getVertexPosition(id,v);o.localToWorld(v);errorsF.push(Math.hypot(v.x-F[3*k],v.y-F[3*k+1],v.z-F[3*k+2])*1000);errorsA.push(Math.hypot(v.x-A[3*k],v.y-A[3*k+1],v.z-A[3*k+2])*1000);let s=o.geometry.attributes.skinWeight;firstWeightSumMaxDifference=Math.max(firstWeightSumMaxDifference,Math.abs(s.getX(id)+s.getY(id)+s.getZ(id)+s.getW(id)-1));}
 result.parts[name]={actualRows:x.ids.length,actualGeometryAttributes:Object.keys(o.geometry.attributes),actualStockVsFull8_mm_max:Math.max(...errorsF),actualStockVsFirst4Normalized_mm_max:Math.max(...errorsA),actualNormalizedSkinWeightSumError:firstWeightSumMaxDifference,actualStockVsFull8_mm_rms:Math.sqrt(errorsF.reduce((a,b)=>a+b*b,0)/errorsF.length),actualStockVsFirst4_mm_rms:Math.sqrt(errorsA.reduce((a,b)=>a+b*b,0)/errorsA.length)};
}
window.RECEIPT=result;document.title='READY'
})().catch(e=>{window.ERROR=String(e.stack||e);document.title='FAILED'});
