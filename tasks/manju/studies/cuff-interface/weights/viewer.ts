import * as T from 'three';
import {GLTFLoader} from 'three/examples/jsm/loaders/GLTFLoader.js';
const W=330,H=370,cols=4;const sheet=document.createElement('canvas');sheet.width=W*cols;sheet.height=H*2;document.body.appendChild(sheet);const ctx=sheet.getContext('2d')!;
const cfg=JSON.parse(document.querySelector('#config')!.textContent!);const renderer=new T.WebGLRenderer({antialias:true,preserveDrawingBuffer:true,alpha:false});renderer.setPixelRatio(1);renderer.outputColorSpace=T.SRGBColorSpace;renderer.toneMapping=T.NoToneMapping;renderer.setSize(W,H,false);
const scene=new T.Scene();scene.background=new T.Color(0xf3f0eb);scene.add(new T.HemisphereLight(0xfff7e9,0xa1a4ba,.85));const key=new T.DirectionalLight(0xfff8ef,1.8);scene.add(key);const fill=new T.DirectionalLight(0xd6e1ff,.3);scene.add(fill);
function bytes(id:string){const s=atob(document.querySelector('#'+id)!.textContent!.trim());const a=new Uint8Array(s.length);for(let i=0;i<s.length;i++)a[i]=s.charCodeAt(i);return a.buffer}
const load=(id:string)=>new Promise<any>((resolve,reject)=>new GLTFLoader().parse(bytes(id),'',resolve,reject));
function roster(g:any){const r:any[]=[];g.scene.traverse((o:any)=>{if(o.isMesh&&(/blouse.*sleeve|sleeve.*cuff/.test(o.name))){r.push({name:o.name,material:o.material?.name,indices:o.geometry.index?.count,skin:!!o.isSkinnedMesh})}});return {clips:g.animations.map((x:any)=>x.name),wristMeshes:r}}
function view(g:any,v:any){let mixer:T.AnimationMixer|undefined;
 if(v.clip){mixer=new T.AnimationMixer(g.scene);const cl=g.animations.find((c:any)=>c.name===v.clip);if(!cl)throw Error('Missing actual native clip');mixer.clipAction(cl).setLoop(T.LoopOnce,1).play();mixer.setTime(v.time);g.scene.updateMatrixWorld(true)}
 const yaw=v.yaw*Math.PI/180,A=new T.Vector3(Math.sin(yaw),0,Math.cos(yaw)),right=new T.Vector3(Math.cos(yaw),0,-Math.sin(yaw)),target=new T.Vector3(...v.target),span=v.span;const c=new T.OrthographicCamera(-span*W/H/2,span*W/H/2,span/2,-span/2,.01,10);c.position.copy(target).addScaledVector(A,3);c.lookAt(target);c.updateProjectionMatrix();
 key.position.copy(right).multiplyScalar(-.45).add(new T.Vector3(0,.55,0)).addScaledVector(A,.7);fill.position.copy(right).multiplyScalar(.25).add(new T.Vector3(0,.3,0)).addScaledVector(A,.8);scene.add(g.scene);renderer.render(scene,c);scene.remove(g.scene);return renderer.domElement
}
(async()=>{document.title='LOADING';const old=await load('head'),next=await load('groom');const rr=[roster(old),roster(next)];if(rr.some(x=>x.wristMeshes.length!==8))throw Error('Unexpected native wrist roster '+JSON.stringify(rr));
 for(let a=0;a<2;a++){const g=a===0?old:next;for(let i=0;i<cfg.views.length;i++){ctx.drawImage(view(g,cfg.views[i]),i*W,a*H)}}
 (window as any).__receipt={backend:'Three r'+T.REVISION+' GLTFLoader stock MeshStandardMaterial + AnimationMixer native wave',rosters:rr,cameras:cfg.views,sheet:[W*cols,H*2],tile:[W,H]};document.title='READY';document.body.dataset.status='READY';
})().catch(e=>{document.title='ERROR';document.body.dataset.error=String(e);console.error(e)});
