import fs from 'node:fs';
import {pathToFileURL} from 'node:url';
import path from 'node:path';
const root=process.env.ANIMAKE_REPO_ROOT;
if(!root)throw Error('Set ANIMAKE_REPO_ROOT to the verified repository checkout');
const THREE=await import(pathToFileURL(path.join(root,'node_modules/three/build/three.module.js')));
const {FBXLoader}=await import(pathToFileURL(path.join(root,'node_modules/three/examples/jsm/loaders/FBXLoader.js')));
const manager=new THREE.LoadingManager();
const dummy={path:'',setPath(x){this.path=x;return this;},load(s){return new THREE.Texture();}};
manager.addHandler(/.*/,dummy);
globalThis.window={URL:{createObjectURL:()=>''}};
function read(path){
 const buf=fs.readFileSync(path);const ab=buf.buffer.slice(buf.byteOffset,buf.byteOffset+buf.byteLength);
 const root=new FBXLoader(manager).parse(ab,'');
 root.updateMatrixWorld(true);
 let meshes={};root.traverse(o=>{
  if(!o.isMesh)return;
  const g=o.geometry;
  let ro={triangles:(g.index?.count??g.attributes.position.count)/3,vertices:g.attributes.position.count,morphNames:Object.keys(o.morphTargetDictionary??{}),skin:o.isSkinnedMesh??false,weightCount:g.attributes.skinWeight?.count??0,bones:o.skeleton?.bones.map(x=>x.name)??[],groups:g.groups.map(x=>({...x})),uvCount:g.attributes.uv?.count??0};
  if(o.name=='Body'){
   ro.blinkIndex=o.morphTargetDictionary.EYE_close;ro.mouthIndex=o.morphTargetDictionary.A;
   for(const k of ['EYE_close','A']){
    const i=o.morphTargetDictionary[k];const p=g.morphAttributes.position[i];let max=0,nonzero=0;for(let j=0;j<p.count;j++){const a=Math.hypot(p.getX(j),p.getY(j),p.getZ(j));max=Math.max(max,a);nonzero+=a>1e-8;}
    ro[k]={max,nonzero};
   }
  }
  meshes[o.name]=ro;
 });
 return {meshes,animations:root.animations.map(a=>({name:a.name,tracks:a.tracks.length,duration:a.duration}))};
}
const a=read('Akane-PC-original-exact.fbx'),b=read('Akane-PC-affine-opt.fbx');
console.log('source/candidate actual runtime counts',a.meshes.Body.triangles,b.meshes.Body.triangles);
if(a.meshes.Body.triangles-b.meshes.Body.triangles!==8)throw Error('native reader triangle difference mismatch');
if(JSON.stringify(a.meshes.Body.morphNames)!==JSON.stringify(b.meshes.Body.morphNames))throw Error('morph channels lost');
if(JSON.stringify(a.meshes.Body.bones)!==JSON.stringify(b.meshes.Body.bones))throw Error('bone identities lost');
for(const k of Object.keys(a.meshes))if(k!=='Body'&&JSON.stringify(a.meshes[k])!==JSON.stringify(b.meshes[k]))throw Error('nonselected topology different '+k);
if(JSON.stringify(a.animations)!==JSON.stringify(b.animations))throw Error('animations altered');
fs.writeFileSync('three-native-readback.json',JSON.stringify({scope:'Stock Three r179 FBXLoader actual native geometry/skin/morph parse; dummy texture loader only, CPU comparison renders actual original atlas separately',source:a,candidate:b},null,2)+'\n');
console.log('actual stock FBXLoader',a.meshes.Body.triangles,b.meshes.Body.triangles,a.meshes.Body.morphNames.length,b.meshes.Body.morphNames.length,a.meshes.Body.bones.length,b.meshes.Body.bones.length);
