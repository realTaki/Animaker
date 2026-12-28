import * as T from 'three';import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js';
const W=400,H=520,angles=[0,45,-45],states=[{id:'open',t:0},{id:'half',t:.21},{id:'closed',t:.42},{id:'smile',t:.68}];
const renderer=new T.WebGLRenderer({antialias:false,alpha:false,preserveDrawingBuffer:true});renderer.setPixelRatio(1);renderer.setSize(3*W,4*H,false);renderer.outputColorSpace=T.SRGBColorSpace;renderer.toneMapping=T.NoToneMapping;document.body.style.margin='0';document.body.appendChild(renderer.domElement);renderer.setScissorTest(true);
const scene=new T.Scene();scene.background=new T.Color(14014431);const lamp=new T.DirectionalLight(16775410,2.2);lamp.position.set(-2,4,5);scene.add(lamp,new T.HemisphereLight(16119295,8420491,1.2));
const cam=new T.OrthographicCamera(-.17*W/H,.17*W/H,.17,-.17,.01,100),loader=new GLTFLoader();
const sha=async (b:ArrayBuffer)=>Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',b)),x=>x.toString(16).padStart(2,'0')).join('');
(async()=>{
 const bytes=Uint8Array.from(atob(document.querySelector('#glb')!.textContent!.trim()),s=>s.charCodeAt(0));const asset=await loader.parseAsync(bytes.buffer,'');scene.add(asset.scene);asset.scene.updateMatrixWorld(true);
 const ms:T.Mesh[]=[];asset.scene.traverse(o=>{if((o as T.Mesh).isMesh)ms.push(o as T.Mesh);});const lid=ms.filter(m=>/^Upper_eyelid_skin/.test(m.name));
 const c=new T.Vector3();for(const m of lid){const p=m.geometry.getAttribute('position'),v=new T.Vector3();for(let i=0;i<49;i++){v.fromBufferAttribute(p,i);m.localToWorld(v);c.add(v)}}c.multiplyScalar(1/(49*lid.length));c.z=asset.scene.getObjectByName('Head')!.getWorldPosition(new T.Vector3()).z;c.copy(asset.scene.getObjectByName('Head')!.getWorldPosition(new T.Vector3()));c.y+=.108;
 const orig=ms.map(m=>m.material);const idmat=(v:number)=>new T.MeshBasicMaterial({color:v,side:T.DoubleSide});
 const lash=idmat(0xff0000),optic=idmat(0x00ff00),other=idmat(0x0000ff),lower=idmat(0xffff00);
 const clip=asset.animations.find(a=>a.name==='Q4_e2_Blink_CloseSmile_Open');if(!clip)throw Error('missing clip');const mixer=new T.AnimationMixer(asset.scene);const action=mixer.clipAction(clip).setLoop(T.LoopOnce,1);action.clampWhenFinished=true;action.play();
 const receipt:any={sourceSha256:await sha(bytes.buffer),target:c.toArray(),clip:clip.name,tracks:clip.tracks.length,meshCount:ms.length,states:[],camera:{},size:[W,H]};
 const isHair=(m:T.Mesh)=>['Hair','Temporal_roots'].includes(m.name);const isUpper=(m:T.Mesh)=>/^Physical_tapered_upper_lash/.test(m.name);
 for(let j=0;j<4;j++){
   const id=j>=4,s=states[j%4];mixer.setTime(s.t);asset.scene.updateMatrixWorld(true);
   if(!id)receipt.states.push({id:s.id,t:s.t,weights:ms.filter(m=>m.morphTargetInfluences&&m.morphTargetInfluences.length===4).map(m=>({name:m.name,w:m.morphTargetInfluences!.slice()}))});
   scene.background=new T.Color(id?0:14014431);
   ms.forEach((m,k)=>{m.visible=!isHair(m);m.material=id?(isUpper(m)?lash:/Sclera_and_fixed_iris/.test(m.name)?optic:/Tapered_lower_lash|Lower_waterline/.test(m.name)?lower:other):orig[k]});
   for(let i=0;i<angles.length;i++){const q=angles[i],a=T.MathUtils.degToRad(q);cam.position.set(c.x+5*Math.sin(a),c.y,c.z+5*Math.cos(a));cam.lookAt(c);cam.updateMatrixWorld(true);
    renderer.setViewport(i*W,(3-j)*H,W,H);renderer.setScissor(i*W,(3-j)*H,W,H);renderer.render(scene,cam);
    receipt.camera[q]={world:cam.matrixWorld.toArray(),projection:cam.projectionMatrix.toArray()};}
 }
 (window as any).receipt=receipt;document.title='READY';
})().catch(e=>{document.title='ERROR';document.body.textContent=String(e);console.error(e)});
