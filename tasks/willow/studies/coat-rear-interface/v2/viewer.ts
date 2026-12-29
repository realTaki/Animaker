import * as T from 'three';
import {GLTFLoader} from 'three/examples/jsm/loaders/GLTFLoader.js';
const CW=300,H=338,W=CW*5,HEIGHT=H*2;
const sheet=document.createElement('canvas');sheet.width=W;sheet.height=HEIGHT;document.body.appendChild(sheet);const ctx=sheet.getContext('2d')!;
const mask=document.createElement('canvas');mask.width=CW;mask.height=H;const mc=mask.getContext('2d')!;
const cfg=JSON.parse(document.querySelector('#config')!.textContent!);
const renderer=new T.WebGLRenderer({antialias:true,preserveDrawingBuffer:true,alpha:false});
renderer.setPixelRatio(1);renderer.outputColorSpace=T.SRGBColorSpace;renderer.toneMapping=T.NoToneMapping;
renderer.setClearColor(0xf3f0eb);
const scene=new T.Scene();scene.background=new T.Color(0xf3f0eb);
const amb=new T.HemisphereLight(0xfff7e9,0xa1a4ba,.75);scene.add(amb);
const key=new T.DirectionalLight(0xfff8ef,2.);scene.add(key);
const fill=new T.DirectionalLight(0xd6e1ff,.3);scene.add(fill);
const fromData=(id:string)=>{const s=atob(document.querySelector('#'+id)!.textContent!.trim());const a=new Uint8Array(s.length);for(let i=0;i<s.length;i++)a[i]=s.charCodeAt(i);return a.buffer};
const load=(id:string)=>new Promise<any>((resolve,reject)=>new GLTFLoader().parse(fromData(id),'',r=>resolve(r),reject));
function camera(v:any){
 const yaw=v.yaw*Math.PI/180,right=new T.Vector3(Math.cos(yaw),0,-Math.sin(yaw)),back=new T.Vector3(Math.sin(yaw),0,Math.cos(yaw)),up=new T.Vector3(0,1,0);
 const width=Math.round(v.w/v.h*H),span=v.span,cam=new T.OrthographicCamera(-span*v.w/v.h/2,span*v.w/v.h/2,span/2,-span/2,.01,10);
 const t=new T.Vector3(...v.target);cam.position.copy(t).addScaledVector(back,3);cam.up.copy(up);cam.lookAt(t);cam.updateProjectionMatrix();cam.updateMatrixWorld(true);return {cam,width,right,back,up}
}
function render(g:T.Group,c:any){
 scene.background=new T.Color(0xf3f0eb);amb.visible=true;key.visible=true;fill.visible=true;scene.add(g);
 key.position.copy(c.right).multiplyScalar(-.45).addScaledVector(c.up,.55).addScaledVector(c.back,.7);
 fill.position.copy(c.right).multiplyScalar(-.25).addScaledVector(c.up,.3).addScaledVector(c.back,.8);
 renderer.setSize(c.width,H,false);renderer.render(scene,c.cam);scene.remove(g);return renderer.domElement
}
function roster(g:T.Group){
 let triangles=0;const selected:any[]=[];g.traverse(o=>{if((o as T.Mesh).isMesh){const m=o as T.Mesh;triangles+=(m.geometry.index?.count??m.geometry.getAttribute('position').count)/3;
  if(/long.?coat.?tail|coat.?visible.?hem|central.?coat.?return/i.test(m.name+' '+JSON.stringify(m.userData)))selected.push({name:m.name,triangles:(m.geometry.index?.count??m.geometry.getAttribute('position').count)/3,skin:!!(m as T.SkinnedMesh).isSkinnedMesh});}});
 if(triangles!==59520&&triangles!==59756)throw Error('unexpected actual scene triangle count '+triangles);
 return {triangles,selected};
}
function diagnosticLegMask(g:T.Group,c:any){
 const restore:Array<[T.Mesh,T.Material|T.Material[]]>=[],temp:T.Material[]=[];
 g.traverse(o=>{if((o as T.Mesh).isMesh){const m=o as T.Mesh,old=m.material;restore.push([m,old]);
 const name=m.name+' '+JSON.stringify(m.userData);const side=Array.isArray(old)?old[0].side:old.side;
 const t=new T.MeshBasicMaterial({color:/^leg.?[RL](?:\b|_|\s)/i.test(name)?0xffffff:0,side,toneMapped:false});temp.push(t);m.material=t}});
 amb.visible=false;key.visible=false;fill.visible=false;scene.background=new T.Color(0);scene.add(g);renderer.setSize(c.width,H,false);renderer.render(scene,c.cam);scene.remove(g);
 mc.fillStyle='black';mc.fillRect(0,0,CW,H);mc.drawImage(renderer.domElement,Math.round((CW-c.width)/2),0);
 for(const [x,m]of restore)x.material=m;for(const m of temp)m.dispose();
}
(async()=>{document.title='LOADING';const a=await load('head'),b=await load('groom');const roles=[a,b];const rows=roles.map(g=>roster(g.scene));
 ctx.fillStyle='#f3f0eb';ctx.fillRect(0,0,W,HEIGHT);
 const cs=cfg.views.map(camera);
 for(let j=0;j<4;j++)for(let i=0;i<2;i++){const c=cs[j];ctx.drawImage(render(roles[i].scene,c),j*CW+Math.round((CW-c.width)/2),i*H)}
 diagnosticLegMask(b.scene,cs[3]);
 const poses=[];
 for(let i=0;i<2;i++){
  const g=roles[i];const clip=g.animations.find((c:any)=>c.name==='Willow_idle_turn_demo');if(!clip)throw Error('original native idle clip missing');
  const mix=new T.AnimationMixer(g.scene),act=mix.clipAction(clip);act.play();mix.setTime(1);g.scene.updateMatrixWorld(true);
  poses.push({clip:clip.name,time:mix.time,duration:clip.duration});
  const c=cs[3];ctx.drawImage(render(g.scene,c),4*CW+Math.round((CW-c.width)/2),i*H)
 }
 (window as any).__receipt={backend:'Three.js '+T.REVISION+' actual GLTFLoader/stock material and AnimationMixer',rosters:rows,poses,cameras:cfg.views,sheet:[W,HEIGHT],tile:[CW,H],mask:mask.toDataURL('image/png').split(',')[1]};
 document.body.dataset.status='READY';document.title='READY';
})().catch(e=>{console.error(e);document.body.dataset.error=String(e);document.title='ERROR'});
