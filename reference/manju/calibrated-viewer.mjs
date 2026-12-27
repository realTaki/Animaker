import {renderGeometryReceipt} from './render-receipt.mjs';
import {neckToneSupport} from './neck-tone.mjs';
import * as T from 'three';
import {makeBust} from './model.mjs';
import {makeOrbitalBust} from './semantic-face.mjs';
import {makeExplicitBust} from './direct-mesh.mjs';
const renderer=new T.WebGLRenderer({canvas:document.querySelector('canvas'),antialias:true,alpha:false,preserveDrawingBuffer:true});
const scene=new T.Scene();scene.background=new T.Color('#ede8e2');
scene.add(new T.AmbientLight(0xfffaf9,1.79));const sun=new T.DirectionalLight(0xfff4ec,1.55);sun.position.set(-2,4,4);scene.add(sun);
const cam=new T.OrthographicCamera(-.65,.65,.65,-.65,.02,50);
const stages={},characterRoots={};
const kinds=new Set(['seed','sculpt','sculpt-connected','direct-seed','direct-sculpt','direct-relaxed','direct-dense','semantic-full','semantic-ear-shift','semantic-ear-fork','semantic-ear-retopo','semantic-ear-retopo-fork','semantic-face-sculpt-retopo-fork','semantic-face-sculpt-eye-retopo-fork','semantic-eye-retopo-fork','semantic-face-sculpt-balanced-retopo-fork','semantic-face-sculpt-balanced-eye-retopo-fork','semantic-face-sculpt-balanced-eye-ink-retopo-fork','semantic-face-sculpt-balanced-eye-aperture-ink-retopo-fork','semantic-face-sculpt-balanced-eye-aperture-ink-earlobe-retopo-fork','semantic-face-sculpt-balanced-eye-aperture-ink-earlobe-earink-retopo-fork','semantic-face-sculpt-balanced-eye-aperture-ink-earlobe-ear-balanced-earink-retopo-fork','semantic-face-sculpt-balanced-eye-aperture-ink-earlobe-ear-rim-earink-retopo-fork','semantic-face-sculpt-balanced-eye-aperture-ink-earlobe-ear-rim-earink-ear-topology-retopo-fork','semantic-face-sculpt-balanced-eye-faceted-aperture-ink-earlobe-ear-rim-earink-ear-topology-retopo-fork','semantic-face-sculpt-balanced-eye-faceted-aperture-ink-cheek-earlobe-ear-rim-earink-ear-topology-retopo-fork','semantic-face-sculpt-balanced-eye-faceted-aperture-ink-cheek-jaw-earlobe-ear-rim-earink-ear-topology-retopo-fork','semantic-face-sculpt-balanced-eye-faceted-aperture-ink-cheek-jaw-tone0-earlobe-ear-rim-earink-ear-topology-retopo-fork','semantic-face-sculpt-balanced-eye-faceted-aperture-ink-cheek-jaw-tone1-earlobe-ear-rim-earink-ear-topology-retopo-fork','semantic-face-sculpt-balanced-eye-faceted-aperture-ink-cheek-jaw-tone2-earlobe-ear-rim-earink-ear-topology-retopo-fork','semantic-face-sculpt-balanced-eye-faceted-aperture-ink-cheek-jaw-tone2-jawink-earlobe-ear-rim-earink-ear-topology-retopo-fork','semantic-face-sculpt-balanced-eye-faceted-aperture-ink-cheek-jaw-mask-earlobe-ear-rim-earink-ear-topology-retopo-fork']);
function ensureStage(shape){
 if(stages[shape])return;if(!kinds.has(shape))throw Error('Unknown study state '+shape);
 const stage=new T.Group(),root=shape.startsWith('semantic-')?makeOrbitalBust({withMouth:true,withEars:true,earOffset:shape==='semantic-full'?[0,0]:[.038,-.020],earFork:shape.endsWith('fork')?1:0,earRetopo:shape.includes('retopo'),faceSculpt:shape.includes('balanced')?'balanced':shape.includes('face-sculpt'),eyeSculpt:shape.includes('-faceted-')?'faceted':shape.includes('-aperture-')?'aperture':shape.includes('-eye-'),eyeInkStudy:shape.includes('-faceted-')?'faceted':shape.includes('-ink-'),earLobeStudy:shape.includes('-ear-rim-')?'rim':shape.includes('-ear-balanced-')?'balanced':shape.includes('-earlobe-'),earInkStudy:shape.includes('-ear-topology-')?'topology':shape.includes('-earink-'),cheekStudy:shape.includes('-cheek-'),jawStudy:shape.includes('-jaw-'),neckToneStudy:/-tone[0-2]-/.test(shape)?['long','medium','short'][Number(/-tone([0-2])-/.exec(shape)[1])]:false,jawInkStudy:shape.includes('-jawink-')}).root:shape.startsWith('direct-')?makeExplicitBust(shape.slice(7)):makeBust({hair:false,clothes:shape==='sculpt-connected',shape:shape==='sculpt-connected'?'sculpt':shape,connected:shape==='sculpt-connected'});
 if(shape.includes('-mask-')){
  const head=root.children.find(x=>x.name==='head'),p=head.geometry.attributes.position,c=head.geometry.attributes.color;
  const point=new T.Vector3();
  for(let i=0;i<p.count;i++){point.fromBufferAttribute(p,i);c.setXYZ(i,0,neckToneSupport(point),0)}
  c.needsUpdate=true;root.traverse(o=>{if(o.isMesh&&o!==head)o.material=new T.MeshBasicMaterial({color:0x000000,side:o.material.side})})
 }
 root.position.y=-.5;stage.add(root);scene.add(stage);stages[shape]=stage;characterRoots[shape]=root;
}
const deg=q=>q*Math.PI/180;
const bakedPose=new WeakMap();
function bakePhysicalHeadPose(root,q,roll,pitch){
 const key=roll+':'+pitch;if(key===bakedPose.get(root))return;bakedPose.set(root,key);
 const pivot=new T.Vector3(0,.5,0),mat=new T.Matrix4().makeTranslation(0,.5,0).multiply(new T.Matrix4().makeRotationFromQuaternion(q)).multiply(new T.Matrix4().makeTranslation(0,-.5,0));
 const p=new T.Vector3(),posed=new T.Vector3();
 for(const o of root.children){
  if(o.userData.region==='head-neck'){
   const a=o.geometry.attributes.position;
   if(!o.userData.initialPosition)o.userData.initialPosition=a.array.slice();
   const b=o.userData.initialPosition;
   for(let i=0;i<a.count;i++){
    p.fromArray(b,i*3);posed.copy(p).sub(pivot).applyQuaternion(q).add(pivot);
    let t=Math.max(0,Math.min(1,(p.y+.34)/.36));t=t*t*(3-2*t);
    p.lerp(posed,t);a.setXYZ(i,p.x,p.y,p.z);
   }
   a.needsUpdate=true;o.geometry.computeVertexNormals();o.geometry.computeBoundingSphere();
  }else if(o.userData.region==='face-anchor'){
   if(!o.userData.initialMatrix){o.updateMatrix();o.userData.initialMatrix=o.matrix.clone()}
   o.matrixAutoUpdate=false;o.matrix.copy(mat).multiply(o.userData.initialMatrix);
  }
 }
}
function draw(shape,roll,pitch,scale,yaw,dx,dy,size=560,span=1.30,vertical=0,wire=false){
 ensureStage(shape);
 for(const [k,o] of Object.entries(stages)){o.visible=k===shape}
 const stage=stages[shape];
 // Exactly the common rigid physical pose used by the contour fitting.
 const q=new T.Quaternion().setFromAxisAngle(new T.Vector3(0,0,1),deg(roll));
 q.multiply(new T.Quaternion().setFromAxisAngle(new T.Vector3(1,0,0),deg(pitch)));
 if(shape.startsWith('semantic-')||shape==='sculpt-connected'||shape.startsWith('direct-')){stage.quaternion.identity();bakePhysicalHeadPose(characterRoots[shape],q,roll,pitch)}else stage.quaternion.copy(q);
 stage.scale.setScalar(scale);const selected=characterRoots[shape];const skin=selected.children.find(x=>x.name==='head');if(skin)skin.material.wireframe=wire;const ink=selected.children.find(x=>x.name==='head / silhouette');if(ink)ink.visible=!wire;
 const a=deg(yaw),right=new T.Vector3(Math.cos(a),0,-Math.sin(a)),viewOrigin=right.multiplyScalar(-dx).add(new T.Vector3(0,-dy+vertical,0));
 cam.position.set(5*Math.sin(a),0,5*Math.cos(a)).add(viewOrigin);cam.lookAt(viewOrigin);cam.left=-span/2;cam.right=span/2;cam.top=span/2;cam.bottom=-span/2;cam.updateProjectionMatrix();
 renderer.setSize(size,size,false);renderer.render(scene,cam);return renderer.domElement.toDataURL('image/png');
}
async function geometryReceipt(shape){
 ensureStage(shape);const root=characterRoots[shape],head=root.children.find(x=>x.name==='head'),receipt=await renderGeometryReceipt(head,[]);
 return {shape,...receipt}
}
async function materialReceipt(kind){
 ensureStage(kind);const root=characterRoots[kind],g=root.children.find(o=>o.name==='head').geometry,C=g.attributes.color.array;
 const a=new ArrayBuffer(C.length*4),v=new DataView(a);for(let i=0;i<C.length;i++)v.setFloat32(i*4,C[i],true);
 const q=await crypto.subtle.digest('SHA-256',a),sha256=Array.from(new Uint8Array(q)).map(x=>x.toString(16).padStart(2,'0')).join('');
 const ink=root.children.find(o=>o.name==='fixed mandibular surface rim'),stroke=ink?await renderGeometryReceipt(ink,[]):null;
 return {kind,position:await geometryReceipt(kind),color:{count:C.length,sha256},stroke}
}
window.cageStudy={draw,geometryReceipt,materialReceipt};draw('sculpt',0,0,1,0,0,0);
