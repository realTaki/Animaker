import * as THREE from 'three';
import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js';
const C=JSON.parse(document.querySelector('#config').textContent),W=C.width,H=C.height;
const payload=document.querySelector('#groom').textContent.trim(),buf=Uint8Array.from(atob(payload),c=>c.charCodeAt(0)).buffer;
new GLTFLoader().parse(buf,'',g=>{
 const renderer=new THREE.WebGLRenderer({antialias:true,preserveDrawingBuffer:true,alpha:false});
 renderer.setSize(W,H);renderer.setPixelRatio(1);renderer.outputColorSpace=THREE.SRGBColorSpace;renderer.setClearColor(0xb9bec7);
 document.body.style.margin=0;document.body.appendChild(renderer.domElement);
 const s=new THREE.Scene();s.background=new THREE.Color(0xb9bec7);s.add(g.scene);
 s.add(new THREE.HemisphereLight(0xffffff,0x9aaabd,2.0));
 const key=new THREE.DirectionalLight(0xfff6ea,2.2);key.position.set(-2,3,4);s.add(key);
 const rim=new THREE.DirectionalLight(0xcadcf9,0.8);rim.position.set(2,1,-3);s.add(rim);
 const entries=[];g.scene.traverse(m=>{if(m.isMesh)entries.push({m,mat:m.material,name:m.name})});
 const clay=new THREE.MeshStandardMaterial({color:0xc0b9b1,roughness:.92,side:THREE.DoubleSide});
 const wire=new THREE.MeshBasicMaterial({color:0x34485c,wireframe:true,side:THREE.DoubleSide});
 const mixer=new THREE.AnimationMixer(g.scene);let last=null;const panels=[];
 for(let i=0;i<C.panels.length;i++){
  const p=C.panels[i],cols=C.cols,rows=C.rows,rw=W/cols,rh=H/rows,x=i%cols*rw,y=H-(Math.floor(i/cols)+1)*rh;
  if(last)last.stop();mixer.stopAllAction();
  if(p.clip){const c=g.animations.find(c=>c.name===p.clip);if(!c)throw Error('no clip '+p.clip);last=mixer.clipAction(c);last.play();last.time=p.time;mixer.update(0);}
  for(const e of entries){e.m.visible=!p.bare||!/Hair|Groom/.test(e.name);e.m.material=p.mode==='color'?e.mat:clay;}
  const target=new THREE.Vector3(...p.target),height=p.span,c=new THREE.OrthographicCamera(-height*rw/rh/2,height*rw/rh/2,height/2,-height/2,.001,20);let a=p.yaw*Math.PI/180;c.position.copy(target).add(new THREE.Vector3(Math.sin(a)*3,0,Math.cos(a)*3));c.lookAt(target);
  renderer.setViewport(x,y,rw,rh);renderer.setScissor(x,y,rw,rh);renderer.setScissorTest(true);renderer.render(s,c);
  if(p.mode==='wire'){
   // Preserve opaque clay, depth-tested wire overlay; no hidden mesh edges.
   renderer.autoClear=false;clay.polygonOffset=true;clay.polygonOffsetFactor=1;clay.polygonOffsetUnits=1;
   for(const e of entries)e.m.material=wire;renderer.render(s,c);renderer.autoClear=true;
  }
  panels.push(p);
 }
 const posed=entries.map(e=>({name:e.name,triangles:e.m.geometry.index?.count/3,vertices:e.m.geometry.attributes.position.count,skinned:e.m.isSkinnedMesh,morphs:Object.keys(e.m.morphTargetDictionary||{})}));
 document.body.dataset.status='ready';document.title='READY';window.receipt={meshCount:entries.length,triangles:posed.reduce((a,b)=>a+b.triangles,0),clips:g.animations.map(x=>x.name),parts:posed,panels};console.log('NATIVE_RECEIPT',JSON.stringify(window.receipt));
},err=>{document.body.textContent=String(err?.stack??err);document.title='ERROR';});
