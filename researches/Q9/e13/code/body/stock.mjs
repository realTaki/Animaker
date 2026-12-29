import * as T from 'three';
import {GLTFLoader} from 'three/examples/jsm/loaders/GLTFLoader.js';
const cfg=window.CFG;const renderer=new T.WebGLRenderer({antialias:true,preserveDrawingBuffer:true});
renderer.setSize(1280,1280);renderer.setScissorTest(true);renderer.setClearColor(0xf7f4ee,1);renderer.outputColorSpace=T.SRGBColorSpace;renderer.toneMapping=T.NoToneMapping;document.body.style.margin=0;document.body.appendChild(renderer.domElement);
const loader=new GLTFLoader();
const load=buf=>new Promise((r,j)=>loader.parse(Uint8Array.from(atob(buf),c=>c.charCodeAt(0)).buffer,'',r,j));
const look=(g,yaw,clip,row,col)=>{
 let mix=null;if(clip){mix=new T.AnimationMixer(g.scene);mix.clipAction(g.animations.find(x=>x.name===clip)).play();mix.setTime(1)}
 const scene=new T.Scene();scene.add(g.scene);scene.add(new T.HemisphereLight(0xffffff,0xa4a4b1,1.55));let l=new T.DirectionalLight(0xfff8ee,2);l.position.set(-.8,1.5,2);scene.add(l);
 const target=new T.Vector3(0,.59,.035),ang=yaw*Math.PI/180,cam=new T.OrthographicCamera(-.70,.70,.70,-.70,.001,20);cam.position.copy(target).add(new T.Vector3(Math.sin(ang),0,Math.cos(ang)).multiplyScalar(3));cam.lookAt(target);
 let x=320*col,y=320*(3-row);renderer.setViewport(x,y,320,320);renderer.setScissor(x,y,320,320);renderer.render(scene,cam);if(mix){mix.setTime(0);mix.stopAllAction()}
};
(async()=>{let receipt={};let i=0;for(const [nm,buf]of Object.entries(cfg.assets)){
 let g=await load(buf);let mesh=null;g.scene.traverse(o=>{if(o.isSkinnedMesh)mesh=o});if(!mesh)throw Error('no real skinned mesh');
 let stats={triangles:mesh.geometry.index.count/3,renderV:mesh.geometry.attributes.position.count,bones:mesh.skeleton.bones.length,attributes:Object.keys(mesh.geometry.attributes),morphs:mesh.morphTargetInfluences.length,morph_names:Object.keys(mesh.morphTargetDictionary).length,normalTexture:!!mesh.material.normalMap,clips:g.animations.map(c=>({name:c.name,tracks:c.tracks.length,duration:c.duration}))};
 for(let j=0;j<3;j++)look(g,[0,45,90][j],null,i,j);
 look(g,45,'Combined_L',i,3);
 // Real standard Mixer readback selected native vertices (not merely animation presence).
 let a=new T.AnimationMixer(g.scene);a.clipAction(g.animations.find(x=>x.name==='Combined_L')).play();a.setTime(0);g.scene.updateMatrixWorld(true);let V0=[];for(let k=0;k<mesh.geometry.attributes.position.count;k+=Math.max(1,Math.floor(mesh.geometry.attributes.position.count/80))){let v=new T.Vector3();mesh.getVertexPosition(k,v);mesh.localToWorld(v);V0.push([k,v.toArray()])}
 a.setTime(1);g.scene.updateMatrixWorld(true);let n=0,max=0;for(let [k,p]of V0){let v=new T.Vector3();mesh.getVertexPosition(k,v);mesh.localToWorld(v);let d=v.distanceTo(new T.Vector3(...p));n+=d>1e-6?1:0;max=Math.max(max,d)}a.stopAllAction();stats.actual_pose={sampled:V0.length,moved:n,maxDisplacement_m:max};
 receipt[nm]=stats;i++}
 window.RECEIPT=receipt;document.title='DONE';console.log('NATIVE_RECEIPT '+JSON.stringify(receipt));})().catch(e=>{document.title='FAILED';console.error('NATIVE_FAIL '+e.stack)});
