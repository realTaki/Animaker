// No authoring scene, mesh generators, reference imagery or custom hair/face shaders.
import * as T from 'three';
import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js';
import {OrbitControls} from 'three/addons/controls/OrbitControls.js';
import {verifyBytes,verifyLoaded} from './verify-current.mjs';
const $=id=>document.getElementById(id),canvas=$('view'),status=$('status');
async function start(){
 const binary=atob($('glb').textContent.trim()),bytes=new Uint8Array(binary.length);for(let i=0;i<binary.length;i++)bytes[i]=binary.charCodeAt(i);
 const receipt=await verifyBytes(bytes),g=await new GLTFLoader().parseAsync(bytes.buffer,'');
 Object.assign(receipt,verifyLoaded(g));
 const r=new T.WebGLRenderer({canvas,antialias:true,preserveDrawingBuffer:true});r.setPixelRatio(Math.min(devicePixelRatio,2));
 const scene=new T.Scene();scene.background=new T.Color(0xe9e4df);scene.add(g.scene,new T.HemisphereLight(0xfff6ec,0x9ba0b2,1.75));const light=new T.DirectionalLight(0xfff2df,2);light.position.set(-2,3,4);scene.add(light);
 const cam=new T.PerspectiveCamera(30,1,.02,30),controls=new OrbitControls(cam,canvas);const box=new T.Box3().setFromObject(g.scene,true),ctr=box.getCenter(new T.Vector3()),ht=box.max.y-box.min.y;
 function frame(face){let t=ctr.clone(),distance=ht*2.2;if(face){g.scene.getObjectByName('Head').getWorldPosition(t);t.y+=.095;distance=.73}controls.target.copy(t);cam.position.copy(t).add(new T.Vector3(distance*.17,.025,distance));controls.update()}
 function resize(){const w=Math.max(1,canvas.clientWidth),h=Math.max(1,canvas.clientHeight);r.setSize(w,h,false);cam.aspect=w/h;cam.updateProjectionMatrix();r.render(scene,cam)}
 const mixer=new T.AnimationMixer(g.scene),pos=g.scene.getObjectByName('Head'),face=g.scene.getObjectByName('Face'),parts=[];g.scene.traverse(o=>{if(o.isMesh&&o.morphTargetDictionary)parts.push(o)});
 let clip=null,clock=new T.Clock();
 function select(key){mixer.stopAllAction();clip=g.animations.find(c=>c.name===key)||null;r.setAnimationLoop(null);if(clip){mixer.clipAction(clip).reset().play();clock.getDelta();r.setAnimationLoop(()=>{mixer.update(Math.min(.08,clock.getDelta()));r.render(scene,cam)})}else r.render(scene,cam)}
 function setBlink(q){for(const o of parts){const names=['Blink_1_3','Blink_2_3','Blink'];names.forEach((k,i)=>{const slot=o.morphTargetDictionary[k];if(slot!==undefined)o.morphTargetInfluences[slot]=Math.max(0,1-Math.abs(3*q-(i+1)))})}}
 for(const c of g.animations)$('clip').add(new Option(c.name,c.name));$('clip').onchange=e=>select(e.target.value);$('blink').oninput=e=>{setBlink(Number(e.target.value));r.render(scene,cam)};$('mouth').oninput=e=>{face.morphTargetInfluences[face.morphTargetDictionary.Lips_part]=Number(e.target.value);r.render(scene,cam)};$('zoom').onclick=()=>frame(true);$('full').onclick=()=>frame(false);
 controls.addEventListener('change',()=>r.render(scene,cam));frame(false);resize();new ResizeObserver(resize).observe(canvas);
 // The smoke test uses this very loader/mixer; it does not substitute a scene or a rendered plate.
 window.pilotPortable={receipt,clips:g.animations.map(x=>x.name),sample(name,time){select(name);mixer.setTime(time);g.scene.updateMatrixWorld(true);return pos.matrixWorld.toArray()},pose(q,m){select('');setBlink(q);face.morphTargetInfluences[face.morphTargetDictionary.Lips_part]=m;r.render(scene,cam);return {lid:parts.find(o=>o.userData.role==='Upper eyelid skin').morphTargetInfluences.slice(),mouth:face.morphTargetInfluences[face.morphTargetDictionary.Lips_part]}}};
 status.textContent='Current Pilot · standard glTF materials · '+receipt.clips+' animation clips';status.dataset.ready='true';
}
start().catch(e=>{status.dataset.error='true';status.textContent=String(e);console.error(e)});
