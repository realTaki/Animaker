import {renderGeometryReceipt} from './render-receipt.mjs';
import * as T from 'three';
import {makeOrbitalBust} from './semantic-face.mjs';
import {makeLayeredHair} from './layered-hair.mjs';
const scene=new T.Scene();scene.background=new T.Color('#ede8e2');scene.add(new T.AmbientLight(0xfffaf9,1.79));const sun=new T.DirectionalLight(0xfff4ec,1.55);sun.position.set(-2,4,4);scene.add(sun);
const renderer=new T.WebGLRenderer({canvas:document.querySelector('canvas'),antialias:true,preserveDrawingBuffer:true}),cam=new T.OrthographicCamera(-1,1,1,-1,.02,50);
const stage=new T.Group(),useFace=['observed43','observed44','observed45','observed47','observed48','observed51','observed52','observed53','observed54','observed55','observed56','observed57','observed65' ,'observed67'].includes(globalThis.STUDY_FRINGE),root=makeOrbitalBust({withMouth:true,withEars:true,earOffset:[.038,-.020],earFork:1,earRetopo:true,faceSculpt:useFace?'balanced':false,eyeSculpt:globalThis.STUDY_FACETED?'faceted':globalThis.STUDY_APERTURE?'aperture':useFace,eyeInkStudy:globalThis.STUDY_FACETED?'faceted':!!globalThis.STUDY_INK,earLobeStudy:globalThis.STUDY_EAR||false,earInkStudy:globalThis.STUDY_EAR_INK==='topology'?'topology':!!globalThis.STUDY_EAR_INK,cheekStudy:!!globalThis.STUDY_CHEEK,jawStudy:!!globalThis.STUDY_JAW,neckToneStudy:globalThis.STUDY_NECK_TONE||false,jawInkStudy:!!globalThis.STUDY_JAW_INK}).root,frozenHead=globalThis.STUDY_APERTURE?makeOrbitalBust({withMouth:true,withEars:true,earOffset:[.038,-.020],earFork:1,earRetopo:true,clothes:false,faceSculpt:'balanced',eyeSculpt:true}).root.children.find(x=>x.name==='head').geometry:null,frozenSideHead=globalThis.STUDY_CHEEK?makeOrbitalBust({withMouth:true,withEars:true,earOffset:[.038,-.020],earFork:1,earRetopo:true,clothes:false,faceSculpt:useFace?'balanced':false,eyeSculpt:globalThis.STUDY_FACETED?'faceted':globalThis.STUDY_APERTURE?'aperture':useFace,eyeInkStudy:globalThis.STUDY_FACETED?'faceted':!!globalThis.STUDY_INK,earLobeStudy:globalThis.STUDY_EAR||false,earInkStudy:globalThis.STUDY_EAR_INK==='topology'?'topology':!!globalThis.STUDY_EAR_INK}).root.children.find(x=>x.name==='head').geometry:null,L=makeLayeredHair({fringeStudy:globalThis.STUDY_FRINGE||null,headGeometry:frozenHead??root.children.find(x=>x.name==='head').geometry,garmentRoot:root,sideHeadGeometry:frozenSideHead,fringeFlow:globalThis.STUDY_FRINGE_FLOW||null,crownForm:globalThis.STUDY_CROWN_FORM||null,fringeTaper:globalThis.STUDY_FRINGE_TAPER||null,glintStudy:globalThis.STUDY_GLINT_STYLE||null,frontLockShape:globalThis.STUDY_FRONT_LOCK_SHAPE||null,rearReturnShape:globalThis.STUDY_REAR_RETURN_SHAPE||null});root.add(L.root);root.position.y=-.5;stage.add(root);scene.add(stage);
const deg=q=>q*Math.PI/180,pivot=new T.Vector3(0,.5,0);let key='';
function pose(roll,pitch,scale){
 const k=roll+':'+pitch;if(k!==key){key=k;
  const q=new T.Quaternion().setFromAxisAngle(new T.Vector3(0,0,1),deg(roll)).multiply(new T.Quaternion().setFromAxisAngle(new T.Vector3(1,0,0),deg(pitch)));
  const m=new T.Matrix4().makeTranslation(0,.5,0).multiply(new T.Matrix4().makeRotationFromQuaternion(q)).multiply(new T.Matrix4().makeTranslation(0,-.5,0));
  for(const o of root.children){
   if(o===L.root||o.userData.region==='face-anchor'){
    if(!o.userData.fixedInitialMatrix){o.updateMatrix();o.userData.fixedInitialMatrix=o.matrix.clone()}
    o.matrixAutoUpdate=false;o.matrix.copy(m).multiply(o.userData.fixedInitialMatrix);
   }else if(o.userData.region==='head-neck'){
    const a=o.geometry.attributes.position;if(!o.userData.fixedInitialPositions)o.userData.fixedInitialPositions=a.array.slice();
    for(let i=0;i<a.count;i++){
     const p=new T.Vector3().fromArray(o.userData.fixedInitialPositions,3*i),z=p.clone().sub(pivot).applyQuaternion(q).add(pivot);
     let t=Math.max(0,Math.min(1,(p.y+.34)/.36));t=t*t*(3-2*t);p.lerp(z,t);a.setXYZ(i,p.x,p.y,p.z);
    }
    a.needsUpdate=true;o.geometry.computeVertexNormals();o.geometry.computeBoundingSphere()
   }
  }
 }stage.scale.setScalar(scale);
}
function draw(roll,pitch,scale,yaw,dx,dy,size=520,span=1.65,vertical=0,ids=false){
 pose(roll,pitch,scale);const a=deg(yaw),right=new T.Vector3(Math.cos(a),0,-Math.sin(a)),at=right.multiplyScalar(-dx).add(new T.Vector3(0,-dy+vertical,0));cam.position.set(5*Math.sin(a),0,5*Math.cos(a)).add(at);cam.lookAt(at);cam.left=-span/2;cam.right=span/2;cam.top=span/2;cam.bottom=-span/2;cam.updateProjectionMatrix();
 const originals=[],hidden=[],palette=[];
 if(ids){
  const set=new Set(L.records.map(r=>r.mesh));for(const [i,r] of L.records.entries()){
   const rgb=[(37*i+29)%220+20,(83*i+17)%220+20,(17*i+113)%220+20],hex=(rgb[0]<<16)+(rgb[1]<<8)+rgb[2];originals.push([r.mesh,r.mesh.material]);r.mesh.material=new T.MeshBasicMaterial({color:hex});palette.push({name:r.name,rgb})
  }L.root.traverse(o=>{if(o.isMesh&&!set.has(o)){hidden.push([o,o.visible]);o.visible=false}});
 }
 renderer.setSize(size,size,false);renderer.render(scene,cam);const png=renderer.domElement.toDataURL('image/png');
 if(ids){for(const [o,v] of hidden)o.visible=v;for(const [o,m] of originals){o.material.dispose();o.material=m}}
 return {png,palette}
}
function guidePoints(){
 const r=L.records.map(o=>{const p=o.data.vertices;if(o.layer==='scalp')return null;return {name:o.name,root:p.at(-2),tip:p.at(-1),stations:o.data.stations,around:o.data.around}}).filter(Boolean);
 return r
}
async function geometryReceipt(){
 const head=root.children.find(o=>o.name==='head');
 const receipt=await renderGeometryReceipt(head,L.records);
 return {variant:globalThis.STUDY_FRINGE||null,fringeFlow:globalThis.STUDY_FRINGE_FLOW||null,crownForm:globalThis.STUDY_CROWN_FORM||null,fringeTaper:globalThis.STUDY_FRINGE_TAPER||null,glintStudy:globalThis.STUDY_GLINT_STYLE||null,frontLockShape:globalThis.STUDY_FRONT_LOCK_SHAPE||null,rearReturnShape:globalThis.STUDY_REAR_RETURN_SHAPE||null,eyeAperture:!!globalThis.STUDY_APERTURE,eyeInk:!!globalThis.STUDY_INK,eyeMode:globalThis.STUDY_FACETED?'faceted':globalThis.STUDY_APERTURE?'aperture':'default',cheek:!!globalThis.STUDY_CHEEK,jaw:!!globalThis.STUDY_JAW,neckTone:globalThis.STUDY_NECK_TONE||false,jawInk:!!globalThis.STUDY_JAW_INK,ear:globalThis.STUDY_EAR||null,earInk:globalThis.STUDY_EAR_INK,...receipt};
}
window.hairCalibrated={draw,guidePoints,geometryReceipt};
