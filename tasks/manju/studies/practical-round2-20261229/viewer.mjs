import * as T from 'three';
import {GLTFLoader} from 'three/examples/jsm/loaders/GLTFLoader.js';
const cfg=window.CFG,W=cfg.W,H=cfg.H,C=cfg.cols,RR=Math.ceil(cfg.views.length/C);
const cvs=document.createElement('canvas');cvs.width=C*W;cvs.height=RR*H;document.body.style.margin='0';document.body.appendChild(cvs);const ctx=cvs.getContext('2d');
const renderer=new T.WebGLRenderer({antialias:true,preserveDrawingBuffer:true,alpha:false});renderer.setPixelRatio(1);renderer.outputColorSpace=T.SRGBColorSpace;renderer.toneMapping=T.NoToneMapping;renderer.setSize(W,H,false);
const scene=new T.Scene();scene.background=new T.Color(0xf1efed);scene.add(new T.HemisphereLight(0xfff7f3,0xaeb4c2,1.2));const key=new T.DirectionalLight(0xfff7f2,1.65),fill=new T.DirectionalLight(0xdde2fa,.35);scene.add(key,fill);
function load(v){return new Promise((a,b)=>{const s=atob(v),x=new Uint8Array(s.length);for(let i=0;i<s.length;i++)x[i]=s.charCodeAt(i);new GLTFLoader().parse(x.buffer,'',a,b)})}
function stats(g){const p=[];g.scene.traverse(o=>{if(o.isMesh)p.push({name:o.name,v:o.geometry.attributes.position.count,t:o.geometry.index.count/3,skinned:!!o.isSkinnedMesh,morphs:o.morphTargetInfluences?.length??0})});return {parts:p,tri:p.reduce((a,x)=>a+x.t,0),clips:g.animations.map(a=>a.name)}}
const rest=new Map(),saved=new Map();
function restore(g){g.scene.traverse(o=>{if(!rest.has(o))rest.set(o,[o.position.clone(),o.quaternion.clone(),o.scale.clone(),o.morphTargetInfluences?.slice(),o.visible]);const [p,q,s,m,v]=rest.get(o);o.position.copy(p);o.quaternion.copy(q);o.scale.copy(s);if(m)o.morphTargetInfluences.splice(0,m.length,...m);o.visible=v;if(o.isMesh){if(!saved.has(o))saved.set(o,o.material);o.material=saved.get(o)}});g.scene.updateMatrixWorld(true)}
const clayMat=new T.MeshStandardMaterial({color:0xa5a6aa,roughness:.84,side:T.DoubleSide}),wireMat=new T.MeshBasicMaterial({color:0x202734,wireframe:true,side:T.DoubleSide});
function view(g,v){restore(g);if(v.clip){const cl=g.animations.find(a=>a.name==v.clip);if(!cl)throw Error('clip missing '+v.clip);const mix=new T.AnimationMixer(g.scene);mix.clipAction(cl).setLoop(T.LoopOnce,1).play();mix.setTime(v.time);g.scene.updateMatrixWorld(true)}
 g.scene.traverse(o=>{if(o.isMesh){if(v.hide&&v.hide.some(s=>o.name.startsWith(s)))o.visible=false;if(v.only&&!v.only.some(s=>o.name.startsWith(s)))o.visible=false;if(v.mode==='clay')o.material=clayMat;if(v.mode==='wire')o.material=wireMat}});
 const yaw=v.yaw*Math.PI/180,el=(v.elev||0)*Math.PI/180,A=new T.Vector3(Math.sin(yaw)*Math.cos(el),Math.sin(el),Math.cos(yaw)*Math.cos(el)),right=new T.Vector3(Math.cos(yaw),0,-Math.sin(yaw)),target=new T.Vector3(...v.target),span=v.span;
 const c=new T.OrthographicCamera(-span*W/H/2,span*W/H/2,span/2,-span/2,.01,10);c.position.copy(target).addScaledVector(A,3);c.lookAt(target);c.updateProjectionMatrix();
 key.position.copy(right).multiplyScalar(-.42).add(new T.Vector3(0,.6,0)).addScaledVector(A,.85);fill.position.copy(right).multiplyScalar(.25).add(new T.Vector3(0,.3,0)).addScaledVector(A,.7);
 scene.add(g.scene);renderer.render(scene,c);scene.remove(g.scene);return renderer.domElement
}
(async()=>{document.title='LOADING';const data={};for(const [n,v] of Object.entries(cfg.assets))data[n]=await load(v);const roster=Object.fromEntries(Object.entries(data).map(([k,g])=>[k,stats(g)]));for(let i=0;i<cfg.views.length;i++){const v=cfg.views[i];ctx.drawImage(view(data[v.asset],v),(i%C)*W,Math.floor(i/C)*H);if(v.label){ctx.fillStyle='#faf9f6';ctx.fillRect((i%C)*W,Math.floor(i/C)*H+H-20,W,20);ctx.fillStyle='#252832';ctx.font='13px sans-serif';ctx.fillText(v.label,(i%C)*W+3,Math.floor(i/C)*H+H-5)}}
 window.RECEIPT={backend:'Three r'+T.REVISION+' GLTFLoader native stock actual',capture:[cvs.width,cvs.height],roster,views:cfg.views};document.title='READY'})().catch(e=>{window.RECEIPT={error:String(e),stack:e.stack};document.title='FAILED';console.error(e)})
