import * as T from 'three';
import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js';
const W=360,H=390,ids=['gentle','joy','sad','determined','anger','surprise','concern','skeptical','shy'];
const q=new URLSearchParams(location.search),arm=q.get('arm');if(!['generic','personal'].includes(arm))throw Error('invalid arm');
const held=q.get('mode')==='heldid',rows=held?10:12,cols=held?2:4;
const renderer=new T.WebGLRenderer({antialias:true,alpha:false,preserveDrawingBuffer:true});renderer.setSize(cols*W,rows*H,false);renderer.outputColorSpace=T.SRGBColorSpace;renderer.toneMapping=T.NoToneMapping;document.body.style.margin='0';document.body.appendChild(renderer.domElement);renderer.setScissorTest(true);
const scene=new T.Scene();const light=new T.DirectionalLight(0xfff8ee,2.1);light.position.set(-2,4,5);scene.add(light,new T.HemisphereLight(0xfff5e9,0x808ba0,1.25));const cam=new T.OrthographicCamera(-480/(2*1529.4117647058824),480/(2*1529.4117647058824),520/(2*1529.4117647058824),-520/(2*1529.4117647058824),.01,100);const c=new T.Vector3(0,1.554,-.006);
const sha=async b=>Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',b)),x=>x.toString(16).padStart(2,'0')).join('');
try{
 const raw=await(await fetch(arm+'.glb')).arrayBuffer(),asset=await new GLTFLoader().parseAsync(raw,'');scene.add(asset.scene);asset.scene.updateMatrixWorld(true);
 const meshes=[];asset.scene.traverse(m=>{if(m.isMesh)meshes.push(m)});const brow=meshes.filter(m=>/^Neutral_brow_[12]$/.test(m.name));if(brow.length!==2)throw Error('missing brows');
 const orig=meshes.map(m=>m.material);const material={left:new T.MeshBasicMaterial({color:0xff0000,side:T.DoubleSide}),right:new T.MeshBasicMaterial({color:0x00ff00,side:T.DoubleSide}),other:new T.MeshBasicMaterial({color:0x0000ff,side:T.DoubleSide})};
 const mixer=new T.AnimationMixer(asset.scene);const receipt={sha:await sha(raw),size:[W,H],meshCount:meshes.length,baseClips:asset.animations.slice(0,29).map(a=>a.name),states:[],camera:{},worldAtNeutral:[]};
 const state=(id,time)=>{mixer.stopAllAction();for(const b of brow)b.morphTargetInfluences.fill(0);if(id){const clip=asset.animations.find(a=>a.name==='Q4e4_'+id);if(!clip)throw Error('clip absent');const a=mixer.clipAction(clip).reset().setLoop(T.LoopOnce,1);a.clampWhenFinished=true;a.play();mixer.setTime(time);}asset.scene.updateMatrixWorld(true)};
 const world=(m,k)=>{let p=new T.Vector3();m.getVertexPosition(k,p);m.localToWorld(p);return p.toArray()};
 const render=(j,i,yaw,isID)=>{scene.background=new T.Color(isID?0:0xc8ccd3);meshes.forEach((m,k)=>{m.visible=!['Hair','Temporal_roots'].includes(m.name);m.material=isID?(m.name==='Neutral_brow_2'?material.left:m.name==='Neutral_brow_1'?material.right:material.other):orig[k]});const a=yaw*Math.PI/180;cam.position.set(c.x+5*Math.sin(a),c.y,c.z+5*Math.cos(a));cam.lookAt(c);cam.updateMatrixWorld(true);renderer.setViewport(i*W,(rows-1-j)*H,W,H);renderer.setScissor(i*W,(rows-1-j)*H,W,H);renderer.render(scene,cam);receipt.camera[yaw]={world:cam.matrixWorld.toArray(),projection:cam.projectionMatrix.toArray()}};
 for(let j=0;j<rows;j++){
  const id=j===0?null:j<=9?ids[j-1]:'anger',t=j===10?.125:j===11?.25:j===0?0:.5;state(id,t);
  receipt.states.push({id:id||'neutral',time:t,actualBrowWeights:brow.map(m=>[m.name,m.morphTargetInfluences.slice()]),actualWorldCenters:brow.map(m=>[m.name,Array.from({length:45},(_,i)=>world(m,3*i+1))])});
  if(j===0)receipt.worldAtNeutral=brow.map(m=>[m.name,Array.from({length:135},(_,i)=>world(m,i))]);
  if(held){render(j,0,40,true);render(j,1,-40,true)}else{render(j,0,0,false);render(j,1,40,false);render(j,2,-40,false);render(j,3,0,true)}
 }
 receipt.motionSamples=[];
 for(const id of ids){for(const t of [0,.125,.25,.375,.5,.625,.75,.875,1]){state(id,t);receipt.motionSamples.push({id,t,weight:brow.map(m=>m.morphTargetInfluences.slice()),worldCenters:brow.map(m=>[m.name,[0,22,44].map(i=>world(m,i*3+1))])})}}
 window.receipt=receipt;window.capture=()=>renderer.domElement.toDataURL('image/png');document.title='READY';
}catch(e){window.captureError=String(e);document.title='ERROR';console.error(e)}
