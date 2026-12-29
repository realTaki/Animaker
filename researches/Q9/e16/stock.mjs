import * as T from 'three';
import {GLTFLoader} from 'three/examples/jsm/loaders/GLTFLoader.js';
const cfg=window.CFG,renderer=new T.WebGLRenderer({antialias:true,preserveDrawingBuffer:true});
renderer.setSize(1280,960);renderer.setScissorTest(true);renderer.setClearColor(0xf7f4ee,1);renderer.outputColorSpace=T.SRGBColorSpace;renderer.toneMapping=T.NoToneMapping;document.body.style.margin=0;document.body.appendChild(renderer.domElement);
const loader=new GLTFLoader(),load=buf=>new Promise((r,j)=>loader.parse(Uint8Array.from(atob(buf),c=>c.charCodeAt(0)).buffer,'',r,j));
const local=v=>new T.Vector3(...cfg.frame.map(r=>r[0]*v.x+r[1]*v.y+r[2]*v.z));
const target=new T.Vector3(...cfg.center),clip='Knee_L_native_diagnostic_110';
function view(g,theta,tilt,time,row,col){
 let mix=null;if(time){mix=new T.AnimationMixer(g.scene);mix.clipAction(g.animations.find(c=>c.name===clip)).play();mix.setTime(time)}
 const scene=new T.Scene();scene.add(g.scene);scene.add(new T.HemisphereLight(0xffffff,0xa4a4b1,1.55));let l=new T.DirectionalLight(0xfff8ee,2);l.position.copy(target).add(local(new T.Vector3(-.8,1.5,2)));scene.add(l);
 const a=theta*Math.PI/180,b=tilt*Math.PI/180,n=new T.Vector3(Math.sin(b),Math.cos(a)*Math.cos(b),Math.sin(a)*Math.cos(b));const right=new T.Vector3(1,0,0).addScaledVector(n,-n.x).normalize(),up=new T.Vector3().crossVectors(n,right),cam=new T.OrthographicCamera(-.12,.12,.12,-.12,.001,20);cam.up.copy(local(up));cam.position.copy(target).addScaledVector(local(n),3);cam.lookAt(target);
 let x=320*col,y=320*(2-row);renderer.setViewport(x,y,320,320);renderer.setScissor(x,y,320,320);renderer.render(scene,cam);if(mix){mix.setTime(0);mix.stopAllAction()}
}
(async()=>{let receipt={},row=0;for(const [name,b] of Object.entries(cfg.assets)){
 let g=await load(b),mesh=null;g.scene.traverse(o=>{if(o.isSkinnedMesh)mesh=o});if(!mesh)throw Error('No true native skinned mesh');
 const stats={T:mesh.geometry.index.count/3,renderV:mesh.geometry.attributes.position.count,joints:mesh.skeleton.bones.length,morphs:mesh.morphTargetInfluences.length,attrs:Object.keys(mesh.geometry.attributes),normalMap:!!mesh.material.normalMap,clips:g.animations.map(q=>[q.name,q.tracks.length,q.duration])};
 view(g,25,0,0,row,0);view(g,115,0,0,row,1);view(g,25,0,.9,row,2);view(g,115,0,1.1,row,3);
 let m=new T.AnimationMixer(g.scene),action=m.clipAction(g.animations.find(c=>c.name===clip));action.play();m.setTime(0);g.scene.updateMatrixWorld(true);let sample=[];
 for(let i=0;i<mesh.geometry.attributes.position.count;i++){let p=new T.Vector3();mesh.getVertexPosition(i,p);mesh.localToWorld(p);let q=p.clone().sub(target),a=q.dot(local(new T.Vector3(1,0,0)));if(Math.abs(a)<=.09&&q.addScaledVector(local(new T.Vector3(1,0,0)),-a).length()<.07)sample.push([i,p.toArray()]);}
 m.setTime(1.1);g.scene.updateMatrixWorld(true);let moved=0,max=0;for(const [i,p]of sample){let q=new T.Vector3();mesh.getVertexPosition(i,q);mesh.localToWorld(q);let d=q.distanceTo(new T.Vector3(...p));moved+=d>1.e-6;max=Math.max(d,max)}stats.actual_110={selected_renderV:sample.length,moved,maxDisplacement_m:max};m.stopAllAction();receipt[name]=stats;row++;
 }window.RECEIPT=receipt;document.title='DONE'})().catch(e=>{document.title='FAILED';console.error(e.stack)});
