import * as T from 'three';
import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js';
const canvas=document.querySelector('canvas'),renderer=new T.WebGLRenderer({canvas,antialias:true,preserveDrawingBuffer:true});
renderer.setSize(400,400);renderer.setPixelRatio(1);renderer.outputColorSpace=T.SRGBColorSpace;
renderer.toneMapping=T.NoToneMapping;
let scene=new T.Scene();scene.background=new T.Color('#edf0f4');
let root=null,face=null,mesh=null,receipt=null,original=null,rings=null,mouthIndex=null;
const sha=async a=>Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',a))).map(x=>x.toString(16).padStart(2,'0')).join('');
const loader=new GLTFLoader();
const getBuffer=async arm=>{let resp=await fetch('/assets/'+arm);if(!resp.ok) throw new Error('bad asset '+arm);return resp.arrayBuffer();};
const getHead=scene=>{let face=null;scene.traverse(o=>{if(o.isMesh&&o.userData.role==='editable.head') {if(face)throw new Error('multiple face');face=o;}});if(!face)throw new Error('no face');return face};
const camera=new T.OrthographicCamera(-.085,.085,.085,-.085,.01,3);
const hemi=new T.HemisphereLight(0xffffff,0x9faabd,2.0),light=new T.DirectionalLight(0xffffff,2.5);scene.add(hemi,light);
window.loadArm=async arm=>{
 if(root)scene.remove(root);
 const actual=arm==='R194_oldD'?'R194':arm, data=await getBuffer(actual),src=await sha(data);
 const gltf=await loader.parseAsync(data,'/assets/');root=gltf.scene;scene.add(root);root.updateMatrixWorld(true);
 face=getHead(root);mesh=face.geometry;mouthIndex=face.morphTargetDictionary.Lips_part;
 if(mouthIndex===undefined)throw Error('no lips target');
 // Original ordered indices/loop semantics are taken from actual GLB JSON.
 const len=new DataView(data).getUint32(12,true),doc=JSON.parse(new TextDecoder().decode(new Uint8Array(data,20,len)));
 const n=doc.nodes.find(n=>n.extras?.role==='editable.head'),p=doc.meshes[n.mesh].primitives[0];
 rings=p.extras.realMeshEdgeLoops['Oral.seam'];
 let nativeMorph=mesh.morphAttributes.position[mouthIndex];
 if(arm==='R194_oldD'){
   const old=await loader.parseAsync(await getBuffer('R193'),'/assets/');
   const oldFace=getHead(old.scene),ix=oldFace.morphTargetDictionary.Lips_part;
   nativeMorph.copy(oldFace.geometry.morphAttributes.position[ix]);nativeMorph.needsUpdate=true;
 }
 const bytes=a=>a.array.buffer.slice(a.array.byteOffset,a.array.byteOffset+a.array.byteLength);
 const pos=mesh.attributes.position;
 if(face.isSkinnedMesh)face.skeleton.update();
 receipt={arm,actual,sourceSHA:src,vertices:pos.count,triangles:mesh.index.count/3,positionSHA:await sha(bytes(pos)),indexSHA:await sha(bytes(mesh.index)),morphSHA:await sha(bytes(nativeMorph)),pen:[]};
 root.traverse(o=>{if(o.isMesh&&o.name.toLowerCase()==='continuous_neutral_mouth')receipt.pen.push(o.name)});
 return receipt;
};
window.capture=async (weight,yaw,pitch,worldLight)=>{
 root.traverse(o=>{if(o.isMesh&&o.morphTargetDictionary&&o.morphTargetInfluences){
   for(let i=0;i<o.morphTargetInfluences.length;i++)o.morphTargetInfluences[i]=0;
   if(o.morphTargetDictionary.Lips_part!==undefined)o.morphTargetInfluences[o.morphTargetDictionary.Lips_part]=weight;
 }});
 root.updateMatrixWorld(true);root.traverse(o=>{if(o.isSkinnedMesh)o.skeleton.update()});
 const a=yaw*Math.PI/180,b=pitch*Math.PI/180;
 const target=new T.Vector3(0,1.480,.071);
 camera.position.copy(target).addScaledVector(new T.Vector3(Math.sin(a)*Math.cos(b),Math.sin(b),Math.cos(a)*Math.cos(b)),.7);
 camera.lookAt(target);camera.updateMatrixWorld(true);light.position.set(...worldLight);light.target.position.set(0,0,0);
 const pp=[],v=new T.Vector3();
 for(const i of rings[4]){face.getVertexPosition(i,v);face.localToWorld(v);pp.push(v.toArray())}
 const center=pp.reduce((s,v)=>s.map((x,i)=>x+v[i]/pp.length),[0,0,0]);
 renderer.render(scene,camera);renderer.getContext().finish();
 return {weight,yaw,pitch,worldLight,target:target.toArray(),cam:camera.position.toArray(),ring4WorldCenter:center,
  ring4WorldCentresSHA:await sha(new Float32Array(pp.flat()).buffer),canvas:[canvas.width,canvas.height],
  image:canvas.toDataURL('image/png')};
};
document.title='READY';
