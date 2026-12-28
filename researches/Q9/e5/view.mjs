import * as THREE from 'three';
import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js';
const size=450;
const poseRows=[
 ['Neutral / front','',0,0,'head'],
 ['Neutral / +40°','',0,40,'head'],
 ['Blink + jaw / 0.45s / front','Q9e5_BlinkJaw',.45,0,'head'],
 ['Blink + jaw / 0.45s / +40°','Q9e5_BlinkJaw',.45,40,'head'],
 ['Idle_Look / 1.9s / front','Idle_Look',1.9,0,'head'],
 ['Idle_Look / 1.9s / +40°','Idle_Look',1.9,40,'head'],
 ['Walk_Loop / .465s / +40°','Walk_Loop',.465,40,'full'],
 ['Jump_Land / .6333s / +40°','Jump_Land',.6333335041999817,40,'full'],
];
const canvas=document.querySelector('canvas');canvas.width=size*2+36;canvas.height=(size+31)*poseRows.length+43;
const ctx=canvas.getContext('2d');ctx.fillStyle='#f7f8fa';ctx.fillRect(0,0,canvas.width,canvas.height);ctx.fillStyle='#202736';ctx.font='bold 20px sans-serif';
ctx.fillText('Native glTF A',12,28);ctx.fillText('Blender export B',size+24,28);
const r=new THREE.WebGLRenderer({antialias:true,alpha:false,preserveDrawingBuffer:true});r.setSize(size,size);r.setClearColor(0xe1e5eb);r.outputColorSpace=THREE.SRGBColorSpace;r.toneMapping=THREE.NoToneMapping;
const scene=new THREE.Scene();scene.add(new THREE.HemisphereLight(0xffffff,0x7d8898,1.7));const key=new THREE.DirectionalLight(0xffffff,2.25);key.position.set(1.5,2.5,3);scene.add(key);const fill=new THREE.DirectionalLight(0xffffff,0.75);fill.position.set(-2,1,1.3);scene.add(fill);
const loader=new GLTFLoader(), loads=await Promise.all(['A-native.glb','B-compat.glb'].map(fn=>loader.loadAsync(fn)));
for(const v of loads)scene.add(v.scene);
const mixers=loads.map(v=>new THREE.AnimationMixer(v.scene)), rows=[];
for(let ri=0;ri<poseRows.length;ri++){
 const [label,clip,t,yaw,scope]=poseRows[ri];const y=ri*(size+31)+43;ctx.fillStyle='#202736';ctx.font='15px sans-serif';ctx.fillText(label+(scope==='head'?' • hair hidden for facial inspection':''),12,y+20);
 const head=scope==='head',target=new THREE.Vector3(0,head?1.56:.85,0),h=head?.34:1.92;
 const cam=new THREE.OrthographicCamera(-h/2,h/2,h/2,-h/2,.01,20);const a=yaw*Math.PI/180;cam.position.copy(target).add(new THREE.Vector3(3*Math.sin(a),0,3*Math.cos(a)));cam.lookAt(target);cam.updateProjectionMatrix();cam.updateMatrixWorld(true);
 for(let k=0;k<2;k++){
  for(let j=0;j<2;j++)loads[j].scene.visible=j===k;
  const g=loads[k],m=mixers[k];m.stopAllAction();m.setTime(0);
  const choice=clip?g.animations.find(x=>x.name===clip):null;
  if(clip&&!choice){ctx.fillStyle='#f7f8fa';ctx.fillRect(k*(size+12)+12,y+27,size,size);ctx.fillStyle='#be243d';ctx.fillText('missing clip: '+clip,k*(size+12)+25,y+65);continue}
  if(choice){const ac=m.clipAction(choice);ac.reset().setLoop(THREE.LoopOnce,1);ac.clampWhenFinished=true;ac.play();m.setTime(t)}
  for(const n of ['Hair','Temporal_roots']){const ob=g.scene.getObjectByName(n);if(ob)ob.visible=!head}
  scene.updateMatrixWorld(true);g.scene.traverse(v=>{if(v.isSkinnedMesh)v.skeleton.update()});
  r.render(scene,cam);ctx.drawImage(r.domElement,k*(size+12)+12,y+27);
  const samples={};for(const n of ['Upper_eyelid_skin','Physical_tapered_upper_lash','Torso','Legs', k===0?'Face':'Mesh_33']){
   const ob=g.scene.getObjectByName(n);if(!ob?.isMesh)continue;
   samples[n]={vertexCount:ob.geometry.attributes.position.count,weights:ob.morphTargetInfluences??null,points:[0,1,2].map(i=>ob.getVertexPosition(i,new THREE.Vector3()).applyMatrix4(ob.matrixWorld).toArray())};
  }
  rows.push({arm:k===0?'A':'B',label,clip:choice?.name??null,seconds:t,yawPitch:[yaw,0],scope,target:target.toArray(),orthoHeight:h,clipDuration:choice?.duration??null,samples});
 }
}
const info={threeRevision:THREE.REVISION,rows};
window.__receipt=info;document.title='READY';
