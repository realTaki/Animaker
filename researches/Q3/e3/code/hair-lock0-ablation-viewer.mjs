import * as T from '../animaker-manju-62/node_modules/three/build/three.module.js';
import {GLTFLoader} from '../animaker-manju-62/node_modules/three/examples/jsm/loaders/GLTFLoader.js';
import {geometryReceipt,verifyGeometryReceipt} from '../animaker-manju-62/base/qa/geometry-receipt.mjs';
const scene=new T.Scene(),stage=new T.Group(),pivot=new T.Group();scene.add(stage);stage.add(pivot);pivot.position.y=-.5;scene.background=new T.Color('#eee8df');scene.add(new T.AmbientLight(0xfff9ef,2.0));const light=new T.DirectionalLight(0xfff4e6,1.2);light.position.set(-3,4,5);scene.add(light);const cam=new T.OrthographicCamera(-1,1,1,-1,.01,50),r=new T.WebGLRenderer({canvas:document.querySelector('canvas'),antialias:true,preserveDrawingBuffer:true});r.setPixelRatio(1);
let model,mesh,orig,candidate,records,names;function rec(){const a=[...records].map(({name,o})=>({name,positions:Array.from(o.geometry.attributes.position.array),indices:Array.from(o.geometry.index.array)}));return geometryReceipt(a)}
window.ablation={
 async load(args){
   const bytes=Uint8Array.from(atob(args.glb),c=>c.charCodeAt(0));const a=await new GLTFLoader().parseAsync(bytes.buffer,'');model=a.scene;pivot.add(model);names=args.names;
   const by={};model.traverse(o=>{if(o.isMesh){by[o.name]=o;if(o.name.startsWith('hair_detail_'))o.visible=false;}});mesh=by['hair_45_rear_mantle_lock_0'];orig=mesh.geometry.attributes.position.array.slice();candidate=Float32Array.from(args.positions);
   records=[{name:'HEAD',o:by['semantic_063_head']},...names.map((n,i)=>({name:n,o:by[Object.keys(by).find(q=>q.startsWith('hair_'+String(i).padStart(2,'0')+'_'))]}))];const before=await rec();verifyGeometryReceipt(args.expectedOld,before);mesh.geometry.attributes.position.array.set(candidate);mesh.geometry.attributes.position.needsUpdate=true;mesh.geometry.computeVertexNormals();const after=await rec();verifyGeometryReceipt(args.expectedNew,after);return {old:before,candidate:after,onlyPhysical:true};
 },
 draw(use,roll,pitch,scale,yaw,dx,dy,size=520,span=2.5,vertical=-.42){
   mesh.geometry.attributes.position.array.set(use?candidate:orig);mesh.geometry.attributes.position.needsUpdate=true;mesh.geometry.computeVertexNormals();mesh.geometry.computeBoundingSphere();
   const rx=new T.Quaternion().setFromAxisAngle(new T.Vector3(1,0,0),pitch*Math.PI/180),rz=new T.Quaternion().setFromAxisAngle(new T.Vector3(0,0,1),roll*Math.PI/180);stage.quaternion.copy(rz.multiply(rx));stage.scale.setScalar(scale);
   const a=yaw*Math.PI/180,right=new T.Vector3(Math.cos(a),0,-Math.sin(a)),at=right.multiplyScalar(-dx).add(new T.Vector3(0,-dy+vertical,0));cam.position.set(5*Math.sin(a),0,5*Math.cos(a)).add(at);cam.lookAt(at);cam.left=-span/2;cam.right=span/2;cam.top=span/2;cam.bottom=-span/2;cam.updateProjectionMatrix();r.setSize(size,size,false);r.render(scene,cam);return r.domElement.toDataURL('image/png');
 }};
