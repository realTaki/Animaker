import * as T from 'three';import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js';
const cams=JSON.parse(document.querySelector('#cams')!.textContent!), W=480,H=520,rows=6;
const r=new T.WebGLRenderer({antialias:true,alpha:false,preserveDrawingBuffer:true});r.setPixelRatio(1);r.setSize(W*cams.length,H*rows,false);r.outputColorSpace=T.SRGBColorSpace;r.toneMapping=T.NoToneMapping;document.body.style.margin='0';document.body.appendChild(r.domElement);r.setScissorTest(true);
const scene=new T.Scene();scene.background=new T.Color(14014431);const lamp=new T.DirectionalLight(16775410,2.2);lamp.position.set(-2,4,5);scene.add(lamp,new T.HemisphereLight(16119295,8420491,1.2));
const cam=new T.OrthographicCamera(-.17*W/H,.17*W/H,.17,-.17,.01,100),loader=new GLTFLoader();
const sha=async (b:ArrayBuffer)=>Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',b)),x=>x.toString(16).padStart(2,'0')).join('');
(async()=>{
 const bytes=Uint8Array.from(atob(document.querySelector('#glb')!.textContent!.trim()),s=>s.charCodeAt(0));const g=await loader.parseAsync(bytes.buffer,'');scene.add(g.scene);g.scene.updateMatrixWorld(true);
 const c=g.scene.getObjectByName('Head')!.getWorldPosition(new T.Vector3());c.y+=.108;
 const meshes:T.Mesh[]=[];g.scene.traverse(o=>{if((o as T.Mesh).isMesh)meshes.push(o as T.Mesh);});
 const mats=meshes.map(m=>m.material);
 const clay=new T.MeshStandardMaterial({color:0xd4c9bb,roughness:.88,side:T.DoubleSide});
 const hair=new T.MeshBasicMaterial({color:0x0000ff,side:T.DoubleSide}),head=new T.MeshBasicMaterial({color:0xff0000,side:T.DoubleSide}),body=new T.MeshBasicMaterial({color:0x00ff00,side:T.DoubleSide}),optic=new T.MeshBasicMaterial({color:0xffff00,side:T.DoubleSide});
 const isHair=(m:T.Mesh)=>['Hair','Temporal_roots'].includes(m.name);
 const isBody=(m:T.Mesh)=>['Torso','Legs','Coat','Pistol'].includes(m.name);
 const pig=(m:T.Mesh)=>/Neutral_nose_ink|Neutral_brow|Physical_tapered_upper_lash|Fine_raised_lid_crease|Tapered_lower_lash|Lower_waterline/.test(m.name);
 const receipt:any={sourceSha256:await sha(bytes.buffer),meshes:meshes.map(m=>({name:m.name,V:m.geometry.getAttribute('position').count,T:m.geometry.index?.count! /3,role:m.userData.role||null})),clips:g.animations.map(t=>t.name),target:c.toArray(),cameras:{}};
 for(let j=0;j<rows;j++){
  const bare=j===1||j===3||j===5,id=j>=4;
  scene.background=new T.Color(id?0:14014431);
  meshes.forEach((m,k)=>{m.visible=!(bare&&isHair(m))&&!((j===2||j===3)&&pig(m));m.material=id?(isHair(m)?hair:isBody(m)?body:m.name==='Face'?head:optic):(j===2||j===3)?clay:mats[k]});
  for(let i=0;i<cams.length;i++){const q=cams[i],a=T.MathUtils.degToRad(q.yaw),e=T.MathUtils.degToRad(q.pitch||0);cam.position.set(c.x+5*Math.sin(a)*Math.cos(e),c.y+5*Math.sin(e),c.z+5*Math.cos(a)*Math.cos(e));cam.up.set(0,1,0);cam.lookAt(c);if(q.roll)cam.rotateZ(T.MathUtils.degToRad(q.roll));cam.updateMatrixWorld(true);
   r.setViewport(i*W,(rows-1-j)*H,W,H);r.setScissor(i*W,(rows-1-j)*H,W,H);r.render(scene,cam);
   receipt.cameras[q.id]={world:cam.matrixWorld.toArray(),projection:cam.projectionMatrix.toArray(),size:[W,H],yaw:q.yaw};}
 }
 (window as any).receipt=receipt;document.title='READY'
})().catch(e=>{document.title='ERROR';document.body.textContent=String(e);console.error(e)});
