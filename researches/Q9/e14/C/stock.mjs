import * as T from 'three';
import {GLTFLoader} from 'three/examples/jsm/loaders/GLTFLoader.js';
const cfg=window.CFG;const renderer=new T.WebGLRenderer({antialias:true,preserveDrawingBuffer:true});
renderer.setSize(1280,1280);renderer.setScissorTest(true);renderer.setClearColor(0xf7f4ee,1);renderer.outputColorSpace=T.SRGBColorSpace;renderer.toneMapping=T.NoToneMapping;document.body.style.margin=0;document.body.appendChild(renderer.domElement);
const loader=new GLTFLoader();const load=buf=>new Promise((r,j)=>loader.parse(Uint8Array.from(atob(buf),c=>c.charCodeAt(0)).buffer,'',r,j));
const look=(g,theta,tilt,clip,row,col)=>{
 let mix=null;if(clip){mix=new T.AnimationMixer(g.scene);mix.clipAction(g.animations.find(x=>x.name===clip)).play();mix.setTime(1)}
 const scene=new T.Scene();scene.add(g.scene);scene.add(new T.HemisphereLight(0xffffff,0xa4a4b1,1.55));let l=new T.DirectionalLight(0xfff8ee,2);l.position.set(-.8,1.5,2);scene.add(l);
 const target=new T.Vector3(...cfg.origin).add(new T.Vector3(.003,0,0));const a=theta*Math.PI/180,b=tilt*Math.PI/180,n=new T.Vector3(Math.sin(b),Math.cos(a)*Math.cos(b),Math.sin(a)*Math.cos(b));const right=new T.Vector3(1,0,0).addScaledVector(n,-n.x).normalize(),up=new T.Vector3().crossVectors(n,right);const cam=new T.OrthographicCamera(-.095,.095,.095,-.095,.001,20);cam.up.copy(up);cam.position.copy(target).addScaledVector(n,3);cam.lookAt(target);
 let x=320*col,y=320*(3-row);renderer.setViewport(x,y,320,320);renderer.setScissor(x,y,320,320);renderer.render(scene,cam);if(mix){mix.setTime(0);mix.stopAllAction()}
};
(async()=>{let receipt={};let i=0;for(const [nm,buf]of Object.entries(cfg.assets)){
 let g=await load(buf);let mesh=null;g.scene.traverse(o=>{if(o.isSkinnedMesh)mesh=o});if(!mesh)throw Error('no real native skinned mesh');
 let stats={triangles:mesh.geometry.index.count/3,renderV:mesh.geometry.attributes.position.count,bones:mesh.skeleton.bones.length,attributes:Object.keys(mesh.geometry.attributes),clips:g.animations.map(c=>({name:c.name,tracks:c.tracks.length,duration:c.duration}))};
 look(g,25,0,null,i,0);look(g,115,0,null,i,1);look(g,25,0,'Elbow60',i,2);look(g,115,0,'Elbow90',i,3);
 let mixer=new T.AnimationMixer(g.scene);mixer.clipAction(g.animations.find(x=>x.name==='Elbow90')).play();mixer.setTime(0);g.scene.updateMatrixWorld(true);let arr=[];for(let k=0;k<mesh.geometry.attributes.position.count;k+=Math.max(1,Math.floor(mesh.geometry.attributes.position.count/80))){let v=new T.Vector3();mesh.getVertexPosition(k,v);mesh.localToWorld(v);arr.push([k,v.toArray()]);}mixer.setTime(1);g.scene.updateMatrixWorld(true);let changed=0,max=0;for(let[k,q]of arr){let v=new T.Vector3();mesh.getVertexPosition(k,v);mesh.localToWorld(v);let d=v.distanceTo(new T.Vector3(...q));changed+=d>1e-6?1:0;max=Math.max(max,d)}mixer.stopAllAction();
 stats.actual_pose={sampled:arr.length,moved:changed,maxDisplacement_m:max};receipt[nm]=stats;i++;
 }window.RECEIPT=receipt;document.title='DONE';console.log('NATIVE_RECEIPT '+JSON.stringify(receipt));})().catch(e=>{document.title='FAILED';console.error('NATIVE_FAIL '+e.stack)});
