import * as T from 'three';
import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js';
/** Role-only diagnostic from the actual exported asset. No role geometry builder. */
async function main(){
 const bytes=Uint8Array.from(atob((window as any).assetBytes),c=>c.charCodeAt(0)),g=await new GLTFLoader().parseAsync(bytes.buffer,'');
 const r=new T.WebGLRenderer({canvas:document.querySelector('canvas')!,alpha:true,antialias:false,preserveDrawingBuffer:true});r.setSize(900,900);r.setClearColor(0xffffff,0);
 const scene=new T.Scene();scene.add(g.scene);
 const cam=new T.OrthographicCamera(-.235,.235,.235,-.235,.01,20);
 const meshes:T.SkinnedMesh[]=[];g.scene.traverse(o=>{if(o instanceof T.SkinnedMesh)meshes.push(o)});
 const map:{[k:string]:string}={};
 let i=0;for(const m of meshes){const name=m.name.replaceAll('_',' ');const hair=name==='Cream crown'||name==='Inner scalp curtain'||name.endsWith(' solid');const skin=name==='Explicit low polygon head'||name.startsWith('Auricle');
  m.visible=hair||skin;if(!m.visible)continue;
  const red=40+((i*67)%200),green=30+((i*101)%205),blue=35+((i*163)%190);i++;
  const hex=(red<<16)|(green<<8)|blue;const mat=new T.MeshBasicMaterial({color:hex,side:T.DoubleSide,toneMapped:false});m.material=mat;map[[red,green,blue].join(',')]=name;
 }
 const mix=new T.AnimationMixer(g.scene),clip=g.animations.find(c=>c.name==='standing')!;mix.clipAction(clip).play();mix.setTime(0);g.scene.updateMatrixWorld(true);for(const m of meshes)m.skeleton.update();
 const capture=(a:number)=>{mix.stopAllAction();mix.clipAction(g.animations.find(c=>c.name==='Joyful smile')!).reset().play();mix.setTime(1.5);g.scene.updateMatrixWorld(true);for(const m of meshes)m.skeleton.update();const y=1.635;cam.position.set(Math.sin(a*Math.PI/180)*3,y,Math.cos(a*Math.PI/180)*3);cam.lookAt(0,y,0);cam.updateProjectionMatrix();r.render(scene,cam);return r.domElement.toDataURL('image/png')};
 const assetSHA=Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',bytes))).map(x=>x.toString(16).padStart(2,'0')).join('');
 Object.assign(window,{idStudy:{capture,map,assetSHA}});
}
main();
