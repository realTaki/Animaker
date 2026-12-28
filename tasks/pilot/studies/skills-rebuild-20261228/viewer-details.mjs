import * as THREE from 'three';import {GLTFLoader}from 'three/addons/loaders/GLTFLoader.js';
const W=1680,H=1500;const glb=document.querySelector('#groom').textContent.trim();
new GLTFLoader().parse(Uint8Array.from(atob(glb),c=>c.charCodeAt(0)).buffer,'',g=>{
 const rend=new THREE.WebGLRenderer({antialias:true,preserveDrawingBuffer:true});rend.setPixelRatio(1);rend.setSize(W,H);rend.outputColorSpace=THREE.SRGBColorSpace;document.body.style.margin=0;document.body.appendChild(rend.domElement);
 const s=new THREE.Scene();s.background=new THREE.Color('#f1efeb');s.add(g.scene);s.add(new THREE.HemisphereLight(0xfff5eb,0xb6c6e3,2.0));const a=new THREE.DirectionalLight(0xfff1df,2.1);a.position.set(2,3,4);s.add(a);const b=new THREE.DirectionalLight(0xc9dafb,1.5);b.position.set(-3,1,-2);s.add(b);
 const e=[];g.scene.traverse(o=>{if(o.isMesh)e.push({o,mat:o.material,part:o.userData.semantic_part??o.geometry.userData.semantic_part??'',name:o.name})});
 const hair=q=>/(Rear_crown|Blue_nape|Temple_curtain|Fringe)/i.test(q.name)||q.part==='hair';
 const clay=new THREE.MeshStandardMaterial({color:0xbab0a1,roughness:.86,side:THREE.DoubleSide});const wire=new THREE.MeshBasicMaterial({color:0x58545b,wireframe:true,transparent:true,opacity:.42,depthWrite:false,polygonOffset:true,polygonOffsetFactor:-1,polygonOffsetUnits:-1});
 const mix=new THREE.AnimationMixer(g.scene),actions=g.animations.map(c=>mix.clipAction(c));let last=null;
 const restore=()=>{if(last){last.stop();last=null}mix.stopAllAction();g.scene.updateMatrixWorld(true)};
 const camera=(yaw,zoom)=>{const h=zoom==='head'?.34:1.83,cy=zoom==='head'?1.54:.825;let c=new THREE.OrthographicCamera(-h*420/375/2,h*420/375/2,h/2,-h/2,.001,20),a=yaw*Math.PI/180;c.position.set(3*Math.sin(a),cy+.01,3*Math.cos(a));c.lookAt(0,cy,0);return c}
 const frames=[];
 for(let row=0;row<3;row++)for(const yaw of [0,45,90,180])frames.push({yaw,zoom:row===2?'body':'head',bare:row!==2,mode:row===0?'color':'wire'});
 for(const q of [[-1,0],[0,1],[1,.3],[1,.9]])frames.push({yaw:35,zoom:'body',bare:false,mode:'color',clip:q[0],time:q[1]});
 frames.forEach((f,i)=>{restore();if(f.clip>=0){last=actions[f.clip];last.reset().play();mix.setTime(f.time);g.scene.updateMatrixWorld(true)}
 const x=i%4*420,y=H-(Math.floor(i/4)+1)*375;rend.setViewport(x,y,420,375);rend.setScissor(x,y,420,375);rend.setScissorTest(true);for(const q of e){q.o.visible=!f.bare||!hair(q);q.o.material=f.mode==='wire'?clay:q.mat};const c=camera(f.yaw,f.zoom);rend.render(s,c);
 if(f.mode==='wire'){for(const q of e)q.o.material=wire;const bg=s.background;s.background=null;rend.autoClear=false;rend.render(s,c);rend.autoClear=true;s.background=bg}
 });
 document.body.dataset.status='ready';document.title='READY';window.receipt={frames,meshes:e.length,clips:g.animations.map(a=>a.name)};
},err=>{document.body.textContent=String(err.stack??err);document.title='ERROR'});
