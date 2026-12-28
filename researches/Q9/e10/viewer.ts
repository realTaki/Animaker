import * as T from 'three';
import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js';
const cfg=JSON.parse(document.querySelector('#cfg')!.textContent!);
const W=cfg.figure.width_px,H=cfg.figure.height_px,yaws=cfg.figure.yaw_deg,frames=cfg.figure.held_frame_30hz;
const width=W*yaws.length*2,height=H*frames.length;
async function run(){
 const r=new T.WebGLRenderer({antialias:true,preserveDrawingBuffer:true});r.setSize(width,height,false);r.setPixelRatio(1);r.outputColorSpace=T.SRGBColorSpace;r.toneMapping=T.NoToneMapping;r.setClearColor(0xf2f1ed);r.autoClear=true;document.body.append(r.domElement);
 const loader=new GLTFLoader();
 const roles=[] as any[];
 for(const id of ['A','B']){
  const txt=document.querySelector('#'+id)!.textContent!.trim(),b=Uint8Array.from(atob(txt),c=>c.charCodeAt(0));const model=await loader.parseAsync(b.buffer,'');
  const mixer=new T.AnimationMixer(model.scene),act=mixer.clipAction(model.animations.find(a=>a.name===cfg.clip)!);act.setLoop(T.LoopOnce,1);act.clampWhenFinished=true;act.play();
  model.scene.traverse(o=>{if((o as T.Mesh).isMesh)o.frustumCulled=false});
  roles.push({model,mixer});
 }
 const scene=new T.Scene();
 scene.add(new T.HemisphereLight(0xffffff,0xb9abb5,2.0));
 const light=new T.DirectionalLight(0xffffff,2.2);light.position.set(2,4,5);scene.add(light);
 const side=new T.DirectionalLight(0xffffff,0.7);side.position.set(-3,2,-2);scene.add(side);
 const camH=cfg.figure.ortho_height_m,cam=new T.OrthographicCamera(-camH*W/H/2,camH*W/H/2,camH/2,-camH/2,.01,15);
 r.setScissorTest(true);
 for(let f=0;f<frames.length;f++)for(let k=0;k<yaws.length;k++)for(let m=0;m<2;m++){
  const x=W*(2*k+m),y=H*(frames.length-1-f),obj=roles[m];scene.add(obj.model.scene);obj.mixer.setTime(frames[f]/30);scene.updateMatrixWorld(true);
  const native=obj.model.scene.getObjectByName('Willow_character')??obj.model.scene.children[0];
  const pos=native.getWorldPosition(new T.Vector3()),target=new T.Vector3(pos.x,cfg.figure.target_y_m+pos.y,pos.z);const angle=yaws[k]*Math.PI/180;
  cam.position.copy(target).add(new T.Vector3(Math.sin(angle)*4,0,Math.cos(angle)*4));cam.up.set(0,1,0);cam.lookAt(target);cam.updateMatrixWorld(true);
  r.setViewport(x,y,W,H);r.setScissor(x,y,W,H);r.render(scene,cam);scene.remove(obj.model.scene);
 }
 r.setScissorTest(false);document.body.dataset.status='complete actual ordinary GLTFLoader renders';document.title='READY';
}
run().catch(e=>{document.body.textContent='Error: '+e.stack;document.title='ERROR'});
