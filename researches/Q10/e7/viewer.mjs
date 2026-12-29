import * as T from 'three';
import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js';
const param=new URLSearchParams(location.search),arm=param.get('arm');
if(!['source','A','B','C'].includes(arm))throw Error('bad arm');
const C=await (await fetch('stock-protocol.json')).json(),held=C.held_views,W=512,H=512;
const renderer=new T.WebGLRenderer({antialias:true,alpha:false,preserveDrawingBuffer:true});renderer.setSize(W*4,H*2,false);renderer.outputColorSpace=T.SRGBColorSpace;renderer.toneMapping=T.NoToneMapping;renderer.setScissorTest(true);document.body.style.margin='0';document.body.appendChild(renderer.domElement);
const scene=new T.Scene();scene.background=new T.Color(0xe8e4dd);const light=new T.DirectionalLight(0xffffff,2.1);light.position.set(-2,4,5);scene.add(light,new T.HemisphereLight(0xffffff,0x808080,1.25));
const sh=async b=>Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',b)),x=>x.toString(16).padStart(2,'0')).join('');
const bytes=a=>a.buffer.slice(a.byteOffset,a.byteOffset+a.byteLength);
const world=(m,k)=>{let p=new T.Vector3();m.getVertexPosition(k,p);m.localToWorld(p);return p.toArray()};
try {
 const raw=await(await fetch(arm+'-actual.glb')).arrayBuffer(),gltf=await new GLTFLoader().parseAsync(raw,'');
 scene.add(gltf.scene);gltf.scene.updateMatrixWorld(true);const meshes=[];gltf.scene.traverse(m=>{if(m.isMesh)meshes.push(m)});
 const hair=meshes.find(m=>m.name==='Hair');if(!hair||!hair.isSkinnedMesh)throw Error('expected native Hair skinned mesh');
 const geom=hair.geometry, pos=geom.attributes.position,index=geom.index;
 const receipt={sha:await sh(raw),hairV:pos.count,hairT:index.count/3,geometry:{},materialName:hair.material.name,materialMapSize:[hair.material.map.image.width,hair.material.map.image.height],textureChannel:hair.material.map.channel,skinJoints:hair.skeleton.bones.length,allClips:gltf.animations.map(a=>a.name),meshCount:meshes.length,motion:[],cameras:[]};
 for (let key of ['position','normal','skinIndex','skinWeight','uv','uv1']){const z=geom.attributes[key];if(z)receipt.geometry[key]=await sh(bytes(z.array));}
 receipt.geometry.index=await sh(bytes(index.array));
 const samples=[0,Math.floor(pos.count/3),Math.floor(2*pos.count/3),pos.count-1];
 receipt.motion.push({pose:'neutral',world:samples.map(i=>world(hair,i))});
 const mixer=new T.AnimationMixer(gltf.scene),clip=gltf.animations.find(a=>a.name==='Idle_Loop');if(!clip)throw Error('missing original Idle_Loop');
 const action=mixer.clipAction(clip);action.play();mixer.setTime(1.7);gltf.scene.updateMatrixWorld(true);receipt.motion.push({pose:'Idle_Loop@1.7',world:samples.map(i=>world(hair,i))});
 mixer.stopAllAction();gltf.scene.updateMatrixWorld(true);receipt.motion.push({pose:'neutralAfterStop',world:samples.map(i=>world(hair,i))});
 for(let row=0;row<2;row++){
   const cfg=row===0?held.full:held.closeup, roster=row===0?held.yaw_pitch_deg:held.closeup_yaw_pitch_deg;
   const center=new T.Vector3(...cfg.center_m),span=cfg.span_m,cam=new T.OrthographicCamera(-span/2,span/2,span/2,-span/2,.01,100);
   for(let col=0;col<4;col++){
    const [yaw,pitch]=roster[col],a=yaw*Math.PI/180,e=pitch*Math.PI/180;
    cam.position.set(center.x+5*Math.sin(a)*Math.cos(e),center.y+5*Math.sin(e),center.z+5*Math.cos(a)*Math.cos(e));cam.lookAt(center);cam.updateMatrixWorld(true);
    renderer.setViewport(col*W,(1-row)*H,W,H);renderer.setScissor(col*W,(1-row)*H,W,H);renderer.render(scene,cam);receipt.cameras.push({yaw,pitch,world:cam.matrixWorld.toArray(),projection:cam.projectionMatrix.toArray()});
   }
 }
 window.receipt=receipt;window.capture=()=>renderer.domElement.toDataURL('image/png');document.title='READY';
}catch(e){window.captureError=String(e);document.title='ERROR';console.error(e);}
