import * as T from '${ANIMAKE_HISTORICAL_REPO_ROOT}/node_modules/three/build/three.module.js';
import {GLTFLoader} from '${ANIMAKE_HISTORICAL_REPO_ROOT}/node_modules/three/examples/jsm/loaders/GLTFLoader.js';
const cfg=window.CFG,W=cfg.W,H=cfg.H,C=cfg.cols,RR=Math.ceil(cfg.views.length/C);
const canvas=document.createElement('canvas');canvas.width=C*W;canvas.height=RR*H;document.body.style.margin='0';document.body.appendChild(canvas);const ctx=canvas.getContext('2d');
const r=new T.WebGLRenderer({antialias:true,preserveDrawingBuffer:true,alpha:false});r.setPixelRatio(1);r.outputColorSpace=T.SRGBColorSpace;r.setSize(W,H,false);r.toneMapping=T.NoToneMapping;
const scene=new T.Scene();scene.background=new T.Color(0xf7f4ee);scene.add(new T.HemisphereLight(0xffffff,0xa4a4b1,1.55));const light=new T.DirectionalLight(0xfff8ee,2);scene.add(light);
const l=new GLTFLoader();const load=b=>new Promise((a,j)=>l.parse(Uint8Array.from(atob(b),c=>c.charCodeAt(0)).buffer,'',a,j));
function bytes(a){let b=new Uint8Array(a.buffer);let chunks=[];for(let i=0;i<b.length;i+=16384)chunks.push(String.fromCharCode(...b.subarray(i,i+16384)));return btoa(chunks.join(''))}
(async()=>{const g=await load(cfg.assets.target);const map=new Map();const rest=new Map();g.scene.traverse(o=>{let id=g.parser.associations.get(o)?.nodes;if(id!==undefined)map.set(id,o);if(o.isSkinnedMesh)o.frustumCulled=false;rest.set(o,[o.position.clone(),o.quaternion.clone(),o.scale.clone(),o.morphTargetInfluences?.slice()])});
function node(id){let o=map.get(id);if(o)return o;let n=cfg.nodeNames[String(id)];o=g.scene.getObjectByName(n.replaceAll(' ','_'));if(!o)throw Error('Cannot resolve native node '+id+' '+n);return o}
for(let id of cfg.nodes){let o=node(id);if(!o.isSkinnedMesh)throw Error('Not skinned '+id+' '+o.name);if(o.geometry.attributes.position.count!==cfg.nodeCounts[String(id)])throw Error('vertex mismatch '+id)}
function restore(){for (let [o,[p,q,s,m]] of rest){o.position.copy(p);o.quaternion.copy(q);o.scale.copy(s);if(m)o.morphTargetInfluences.splice(0,m.length,...m)}}
function apply(arm,time){restore();const mix=new T.AnimationMixer(g.scene);let a=g.animations.find(x=>x.name===cfg.actions[arm]);if(!a)throw Error('No clip '+arm);mix.clipAction(a).setLoop(T.LoopOnce,1).play();mix.setTime(time);g.scene.updateMatrixWorld(true);g.scene.traverse(o=>{if(o.isSkinnedMesh)o.skeleton.update()});return mix}
const native={};
for(const row of cfg.nativeChecks){
 const mix=apply(row.arm,row.time);const d={};for(let id of cfg.nodes){let o=node(id),p=new Float32Array(o.geometry.attributes.position.count*3),a=new T.Vector3();for(let j=0;j<o.geometry.attributes.position.count;j++){o.getVertexPosition(j,a);o.localToWorld(a);p[3*j]=a.x;p[3*j+1]=a.y;p[3*j+2]=a.z}d[id]={V:p.length/3,T:o.geometry.index.count/3,base64Float32:bytes(p)}}
 if(!native[String(row.heldIndex)])native[String(row.heldIndex)]={};native[String(row.heldIndex)][row.arm]=d;mix.stopAllAction();
}
const cameraDiagnostics=[];for(let i=0;i<cfg.views.length;i++){let v=cfg.views[i],mix=apply(v.arm,v.time);let root=node(cfg.root).getWorldPosition(new T.Vector3()),t=new T.Vector3(...v.target);cameraDiagnostics.push({heldIndex:v.heldIndex,arm:v.arm,actualRuntimeRoot:root.toArray(),fixedDirectRoot:v.directRoot,actualCameraTarget:t.toArray()});scene.add(g.scene);let yaw=v.yaw*Math.PI/180,pi=v.elev*Math.PI/180,n=new T.Vector3(Math.sin(yaw)*Math.cos(pi),Math.sin(pi),Math.cos(yaw)*Math.cos(pi)),right=new T.Vector3(Math.cos(yaw),0,-Math.sin(yaw)),up=new T.Vector3().crossVectors(n,right),s=v.span/2;
let c=new T.OrthographicCamera(-s,s,s,-s,.001,20);c.up.copy(up);c.position.copy(t).addScaledVector(n,3);c.lookAt(t);light.position.copy(t).add(new T.Vector3(-.8,1.5,2));r.render(scene,c);ctx.drawImage(r.domElement,(i%C)*W,Math.floor(i/C)*H);scene.remove(g.scene);mix.stopAllAction()}
window.RECEIPT={backend:'Three r'+T.REVISION+' ordinary GLTFLoader + AnimationMixer physical CPU getVertexPosition',nativeStates:native,clips:g.animations.map(c=>[c.name,c.duration,c.tracks.length]),capture:[canvas.width,canvas.height],cameraDiagnostics,views:cfg.views,nodeMapping:cfg.nodes.map(id=>[id,node(id).name,node(id).geometry.attributes.position.count])};document.title='READY';
})().catch(e=>{window.RECEIPT={error:String(e),stack:e.stack};document.title='FAILED';console.error(e)});
