import * as T from 'three';import {GLTFLoader}from 'three/addons/loaders/GLTFLoader.js';
async function main(){
 const bytes=Uint8Array.from(atob((window as any).assetBytes),x=>x.charCodeAt(0)),a=await new GLTFLoader().parseAsync(bytes.buffer,'');const scene=new T.Scene();scene.add(a.scene);
 const cam=new T.OrthographicCamera(-.23,.23,.23,-.23,.01,20),r=new T.WebGLRenderer({canvas:document.querySelector('canvas')!,alpha:true,antialias:false,preserveDrawingBuffer:true});r.setSize(900,900);r.setClearColor(0xffffff,0);
 const roles: {mesh:T.SkinnedMesh,name:string,hair:boolean,head:boolean}[]=[];a.scene.traverse(m=>{if(m instanceof T.SkinnedMesh){const name=m.name.replaceAll('_',' '),hair=/Cream crown|scalp curtain|Inner layered lock|Back curling curtain|Long side curl|Front cheek lock|Front drape lock|fringe|temple rim|cowlick/i.test(name),head=/Explicit low polygon head|Auricle|Inner ear|White of eye|Iris|Pupil|Upper specular|Physical eyelid ink|Upper lid fold|Warm eyebrow|Mouth |Tiny nose shade|Fixed mandibular ink/i.test(name);roles.push({mesh:m,name,hair,head})}});
 const ids:Record<string,string>={};let i=0;for(const v of roles.filter(v=>v.head||v.hair)){const R=50+i%17*11,G=65+Math.floor(i/17)*30,B=150+(i*37)%98;i++;ids[[R,G,B].join(',')]=v.name;v.mesh.material=new T.MeshBasicMaterial({color:(R<<16)|(G<<8)|B,side:T.DoubleSide,toneMapped:false})}
 const mix=new T.AnimationMixer(a.scene);mix.clipAction(a.animations.find(c=>c.name==='standing')!).reset().play();mix.setTime(0);a.scene.updateMatrixWorld(true);for(const v of roles)v.mesh.skeleton.update();
 function capture(p:number[],crop:number[],hair=true){const [yaw,pitch,roll]=p.slice(0,3).map(T.MathUtils.degToRad),[scale,tx,ty]=p.slice(3),[x0,y0,x1,y1]=crop;
  for(const v of roles)v.mesh.visible=v.head||hair&&v.hair;
  const right=new T.Vector3(Math.cos(yaw),0,-Math.sin(yaw)),up=new T.Vector3(-Math.sin(yaw)*Math.sin(pitch),Math.cos(pitch),-Math.cos(yaw)*Math.sin(pitch)),direction=new T.Vector3(Math.sin(yaw)*Math.cos(pitch),Math.sin(pitch),Math.cos(yaw)*Math.cos(pitch)),target=new T.Vector3(0,1.59,0);
  cam.position.copy(target).addScaledVector(direction,3);cam.up.copy(up).multiplyScalar(Math.cos(roll)).addScaledVector(right,-Math.sin(roll));cam.lookAt(target);cam.left=(x0-tx)/scale;cam.right=(x1-tx)/scale;cam.top=-(y0-ty)/scale;cam.bottom=-(y1-ty)/scale;cam.updateProjectionMatrix();r.render(scene,cam);return r.domElement.toDataURL('image/png')
 }
 const assetSHA=Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',bytes))).map(x=>x.toString(16).padStart(2,'0')).join('');Object.assign(window,{earReview:{capture,ids,assetSHA}})
}main();
