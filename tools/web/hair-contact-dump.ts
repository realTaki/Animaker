/** Re-import the actual GLB, then sample deformed world-space positions for
 * head/hair and garment contact review. Does not generate model geometry. */
import * as T from 'three';
import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js';
import {readFile,writeFile,mkdir} from 'node:fs/promises';
const out=process.argv[2];if(!out)throw Error('Specify private output directory');
await mkdir(out,{recursive:true});
const b=await readFile('dist/willow-wardrobe.glb'),gltf=await new GLTFLoader().parseAsync(b.buffer.slice(b.byteOffset,b.byteOffset+b.byteLength),'');
const meshes:T.SkinnedMesh[]=[];gltf.scene.traverse(o=>{if(o instanceof T.SkinnedMesh)meshes.push(o)});
const mix=new T.AnimationMixer(gltf.scene),at=new T.Vector3();
const label=(m:T.SkinnedMesh)=>m.name.replaceAll('_',' ');
const head=(n:string)=>n==='Explicit low polygon head';
const hair=(n:string)=>n==='Cream crown'||n==='Inner scalp curtain'||n.endsWith(' solid');
const apparel=(n:string)=>/Shoulders and nape|Hands - articulated|Linen chemise - gathered|Folded shoulder roll|Bishop sleeve|Open mantle panel|Bodice - eight panel stays/.test(n);
const motion=process.argv[3]==='--dense';
const poses:[string,number][]=[['standing',0],['greet',0],['offer',0],['Cloth turn and rest',1.20]];
if(motion)for(const t of [.65,.85,1.6,2.1,2.8,4.8])poses.push(['Cloth turn and rest',t]);
for(const [pose,t] of poses){
 mix.stopAllAction();const a=gltf.animations.find(a=>a.name===pose);if(!a)throw Error('Missing pose '+pose);mix.clipAction(a).reset().play();mix.setTime(t);gltf.scene.updateMatrixWorld(true);
 for(const m of meshes)m.skeleton.update();
 const packed=meshes.filter(m=>head(label(m))||hair(label(m))||apparel(label(m))).map(m=>{
   const n=label(m),p=m.geometry.attributes.position,arr=[];for(let i=0;i<p.count;i++){m.getVertexPosition(i,at);at.applyMatrix4(m.matrixWorld);arr.push(...at.toArray());}
   const rest=Array.from(p.array);return {name:n,kind:head(n)?'head':hair(n)?'hair':'apparel',positions:arr,rest,indices:Array.from(m.geometry.index!.array)};
 });
 const file=pose.replaceAll(' ','-')+(t!==0&&motion?'-'+t.toFixed(2):'');await writeFile(out+'/'+file+'.json',JSON.stringify({pose,t,meshes:packed}));
 console.log(pose,packed.length,'actual posed primitives');
}
