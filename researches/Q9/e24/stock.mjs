import * as T from 'three';
import {GLTFLoader} from 'three/examples/jsm/loaders/GLTFLoader.js';
const cfg=window.CFG, S=384;
const r=new T.WebGLRenderer({antialias:true,preserveDrawingBuffer:true});r.setSize(S*4,S*2);r.setScissorTest(true);r.setClearColor(0xf7f4ee,1);r.outputColorSpace=T.SRGBColorSpace;r.toneMapping=T.NoToneMapping;
document.body.style.margin=0;document.body.appendChild(r.domElement);
const loader=new GLTFLoader(),load=b=>new Promise((a,j)=>loader.parse(Uint8Array.from(atob(b),c=>c.charCodeAt(0)).buffer,'',a,j));
function camera(yaw,tilt){let a=yaw*Math.PI/180,b=tilt*Math.PI/180,n=new T.Vector3(Math.sin(a)*Math.cos(b),Math.sin(b),Math.cos(a)*Math.cos(b)),x=new T.Vector3(Math.cos(a),0,-Math.sin(a));let up=new T.Vector3().crossVectors(n,x),s=.18,c=new T.OrthographicCamera(-s,s,s,-s,.001,20),center=new T.Vector3(0,.710,.015);c.up.copy(up);c.position.copy(center).addScaledVector(n,3);c.lookAt(center);return [c,center]}
const views=[{pose:'rest',yaw:15,tilt:0},{pose:'rest',yaw:135,tilt:0},{pose:'left_forward40',yaw:75,tilt:0},{pose:'mixed_walk',yaw:225,tilt:-15}];
async function digest(b){return [...new Uint8Array(await crypto.subtle.digest('SHA-256',b))].map(v=>v.toString(16).padStart(2,'0')).join('')}
(async()=>{let result={scope:'Ordinary static posed GLB snapshots using actual exact native full8 PosedGLB CPU evaluation; stock renderer not claimed to consume 8 skin weights',A_equals_B_native:cfg.A_equals_B_native,A_equals_B_static:cfg.A_equals_B_static,arms:{}};
for(let j=0;j<2;j++){let k=['source','A'][j],a=[];for(let i=0;i<views.length;i++){let v=views[i],id=k+'-'+v.pose,raw=Uint8Array.from(atob(cfg.assets[id]),x=>x.charCodeAt(0));if(await digest(raw)!==cfg.sha[id])throw Error('Snapshot SHA mismatch');let g=await load(cfg.assets[id]);let [c,center]=camera(v.yaw,v.tilt),scene=new T.Scene();scene.add(g.scene);scene.add(new T.HemisphereLight(0xffffff,0xa4a4b1,1.55));let l=new T.DirectionalLight(0xfff8ee,2);l.position.copy(center).add(new T.Vector3(-.8,1.5,2));scene.add(l);scene.updateMatrixWorld(true);
let receipt={};g.scene.traverse(o=>{if(!o.isMesh)return;const p=o.geometry.attributes.position.array;if(o.isSkinnedMesh)throw Error('Unexpected native skin in static snapshot');receipt[o.name]={V:p.length/3,T:o.geometry.index.count/3,position_sha:null};});
for(const [nm,z]of Object.entries(receipt)){let o=g.scene.getObjectByName(nm),p=o.geometry.attributes.position.array,bytes=new Uint8Array(p.buffer,p.byteOffset,p.byteLength);z.position_sha=await digest(bytes);if(z.position_sha!==cfg.expected[id][nm])throw Error('Static actual positions changed by stock reader');}
r.setViewport(i*S,(1-j)*S,S,S);r.setScissor(i*S,(1-j)*S,S,S);r.render(scene,c);a.push({...v,sha:cfg.sha[id],meshes:receipt})}result.arms[k]=a;}
window.RECEIPT=result;document.title='DONE'})().catch(e=>{window.FAIL=String(e.stack);document.title='FAILED';console.error(e.stack)});
