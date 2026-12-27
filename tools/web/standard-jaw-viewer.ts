/** Independent standard asset material review: no procedural builder, role
 * illustration shader or silhouette pass is imported. */
import * as T from 'three';
import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js';
async function main(){
 const bytes=Uint8Array.from(atob((window as any).assetBytes),c=>c.charCodeAt(0));delete (window as any).assetBytes;
 const asset=await new GLTFLoader().parseAsync(bytes.buffer,'');
 const r=new T.WebGLRenderer({canvas:document.querySelector('canvas')!,alpha:true,preserveDrawingBuffer:true,antialias:true});
 r.setSize(900,900);r.setClearColor(0xffffff,0);
 const scene=new T.Scene();scene.add(asset.scene);
 const light=new T.HemisphereLight(0xffffff,0xc1b2a4,1.35),key=new T.DirectionalLight(0xffffff,2.0);scene.add(light,key);
 const cam=new T.OrthographicCamera(-.235,.235,.235,-.235,.01,20),mix=new T.AnimationMixer(asset.scene);
 const meshes:T.SkinnedMesh[]=[];asset.scene.traverse(o=>{if(o instanceof T.SkinnedMesh)meshes.push(o)});
 const skin=meshes.find(m=>m.name==='Explicit_low_polygon_head'),jaw=meshes.find(m=>m.name==='Fixed_mandibular_ink');
 if(!skin?.geometry.getAttribute('color')||!(skin.material instanceof T.MeshStandardMaterial)||!skin.material.vertexColors||!(jaw?.material instanceof T.MeshBasicMaterial))throw Error('Portable head pigment or fixed mandible ink absent from ordinary standard loader');
 for(const m of meshes){m.visible=/Explicit_low_polygon_head|Fixed_mandibular_ink|Auricle|Inner_ear|White_of_eye|Iris|Pupil|Upper_specular|Lower_iris|Physical_eyelid|Upper_lid_fold|Warm_eyebrow|Mouth_|Tiny_nose_shade|crown|curtain|lock|curl|fringe|temple_rim|cowlick/i.test(m.name)}
 function capture(angle:number,clip='standing',time=0,second=false){
  mix.stopAllAction();const c=asset.animations.find(a=>a.name===clip);if(!c)throw Error('Missing real animation');
  mix.clipAction(c).reset().play();mix.setTime(time);asset.scene.updateMatrixWorld(true);for(const m of meshes)m.skeleton.update();
  key.position.set(second?3:-2,4,second?-2:4);
  cam.position.set(Math.sin(angle*Math.PI/180)*3,1.635,Math.cos(angle*Math.PI/180)*3);cam.lookAt(0,1.635,0);cam.updateProjectionMatrix();
  r.render(scene,cam);return r.domElement.toDataURL('image/png');
 }
 Object.assign(window,{portableJaw:{capture,clips:asset.animations.map(a=>a.name),pigment:skin.material.vertexColors,ink:jaw.name}});
}
main();
