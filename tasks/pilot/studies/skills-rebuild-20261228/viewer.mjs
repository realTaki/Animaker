import * as THREE from 'three';
import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js';
const W=1680,H=1500;const glb=document.querySelector('#groom').textContent.trim();
const buf=Uint8Array.from(atob(glb),c=>c.charCodeAt(0)).buffer;
const loader=new GLTFLoader;
loader.parse(buf,'',g=>{
 const rend=new THREE.WebGLRenderer({antialias:true,preserveDrawingBuffer:true});
 rend.setSize(W,H);rend.setPixelRatio(1);rend.outputColorSpace=THREE.SRGBColorSpace;
 rend.setClearColor(0xeeeae4);document.body.style.margin=0;document.body.appendChild(rend.domElement);
 const s=new THREE.Scene();s.background=new THREE.Color('#f1efeb');s.add(g.scene);
 s.add(new THREE.HemisphereLight(0xfff5eb,0xb6c6e3,2.0));const a=new THREE.DirectionalLight(0xfff1df,2.1);a.position.set(2,3,4);s.add(a);
 const b=new THREE.DirectionalLight(0xc9dafb,1.5);b.position.set(-3,1,-2);s.add(b);
 const entries=[];g.scene.traverse(m=>{if(!m.isMesh)return;entries.push({m,mat:m.material,part:m.userData.semantic_part??m.geometry.userData.semantic_part??'',name:m.name})});
 const isHair=e=>e.part==='hair'||/Rear_crown|Blue_underlayer|Temple|Fringe|Side_curtain|lock|bang/i.test(e.name);
 const clay=new THREE.MeshStandardMaterial({color:0xbab0a1,roughness:.84,side:THREE.DoubleSide});
 const neutral=new THREE.MeshStandardMaterial({color:0x8d857a,roughness:.88,side:THREE.DoubleSide,wireframe:true});
 const cam=(yaw,zoom,offset=null,aspect=1)=>{let height=zoom==='body'?1.83:.34,cy=zoom==='body'?.825:1.54;const c=new THREE.OrthographicCamera(-height*aspect/2,height*aspect/2,height/2,-height/2,.001,20);let q=yaw*Math.PI/180;c.position.set(3*Math.sin(q),cy+0.01,3*Math.cos(q));c.lookAt(0,cy,0);return c}
 const panels=[];
 // top two rows are exact full body; bottom two are actual cropped head close-up and unclothed head carrier.
 for(const angle of [0,45,90,180])panels.push({angle,zoom:'body',mode:'color'});
 for(const angle of [0,45,90,180])panels.push({angle,zoom:'body',mode:'clay'});
 for(const angle of [0,45,-45,180])panels.push({angle,zoom:'head',mode:'color'});
 for(const angle of [0,45,90,180])panels.push({angle,zoom:'head',mode:'wire',bare:true});
 for(let i=0;i<panels.length;i++){const p=panels[i],x=i%4*420,y=H-(Math.floor(i/4)+1)*375,rw=420,rh=375;
  for(const e of entries){e.m.visible=!p.bare||!isHair(e);e.m.material=p.mode==='color'?e.mat:p.mode==='clay'?clay:neutral}
  rend.setViewport(x,y,rw,rh);rend.setScissor(x,y,rw,rh);rend.setScissorTest(true);rend.render(s,cam(p.angle,p.zoom,null,rw/rh));
 }
 document.body.dataset.status='ready';document.title='READY';
 window.receipt={meshes:entries.length,clips:g.animations.map(x=>x.name),panels};
},err=>{document.body.textContent=String(err?.stack??err);document.title='ERROR';});
