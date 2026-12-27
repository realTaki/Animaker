import * as T from 'three';
import {GLTFExporter} from 'three/addons/exporters/GLTFExporter.js';
import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js';
import {bakePortableBackfaces} from '../../base/neutral-study/glb-compat.mjs';
import {makeOrbitalBust} from '../../reference/manju/semantic-face.mjs';
import assert from 'node:assert/strict';import {mkdir,writeFile} from 'node:fs/promises';import {join} from 'node:path';
globalThis.self=globalThis;globalThis.FileReader=class{
 readAsArrayBuffer(b){b.arrayBuffer().then(x=>{this.result=x;this.onloadend?.()},e=>this.onerror?.(e))}
 readAsDataURL(b){b.arrayBuffer().then(x=>{this.result='data:'+b.type+';base64,'+Buffer.from(x).toString('base64');this.onloadend?.()},e=>this.onerror?.(e))}
};
const path=process.argv[2];if(!path)throw Error('Usage: export-semantic-morph.mjs OUTPUT_DIRECTORY');await mkdir(path,{recursive:true});
const defaults={withMouth:true,withEars:true,clothes:true,cheekStudy:process.argv.includes('--cheek-fit'),jawStudy:process.argv.includes('--jaw-fit'),neckToneStudy:process.argv.find(x=>x.startsWith('--neck-tone='))?.split('=')[1]||false,jawInkStudy:process.argv.includes('--jaw-ink'),faceSculpt:process.argv.includes('--face-balanced')?'balanced':process.argv.includes('--face-sculpt'),eyeSculpt:process.argv.includes('--eye-faceted')?'faceted':process.argv.includes('--eye-aperture')?'aperture':process.argv.includes('--eye-sculpt'),eyeInkStudy:process.argv.includes('--eye-faceted')?'faceted':process.argv.includes('--eye-ink'),earLobeStudy:process.argv.find(x=>x.startsWith('--ear-lobe='))?.split('=')[1]||false,earInkStudy:process.argv.includes('--ear-ink-topology')?'topology':process.argv.includes('--ear-ink'),...(process.argv.includes('--ear-retopo')?{earOffset:[.038,-.020],earFork:1,earRetopo:true}:{})},keys=['blinkHalf','blinkNear','mouthSmall','mouthWide'],controls=[{eyeOpen:.28},{eyeOpen:.10},{mouthOpen:1.4},{mouthOpen:2}];
const source=makeOrbitalBust(defaults).root,poses=controls.map(c=>makeOrbitalBust({...defaults,...c}).root);
const portableShells=bakePortableBackfaces(source);assert(portableShells>0);for(const p of poses)assert.equal(bakePortableBackfaces(p),portableShells);
function flatten(r){r.updateMatrixWorld(true);const v=[];r.traverse(o=>{if(o.isMesh)v.push(o)});return v}
const neutral=flatten(source),posed=poses.map(flatten);assert(posed.every(v=>v.length===neutral.length));
const names=new Map(),manifest=[],reference=new Map();let targets=0;
const v=new T.Vector3();
for(const [i,m] of neutral.entries()){
 const pp=posed.map(q=>q[i]),name=m.name || 'mesh';assert(pp.every(p=>p.name===m.name),'Mesh ordering mismatch '+name);
 const p=m.geometry.attributes.position,ix=m.geometry.index?.array,inv=m.matrixWorld.clone().invert(),delta=[],normals=[];let movement=0;
 for(const o of pp){
  const q=o.geometry.attributes.position,J=o.geometry.index?.array;assert.equal(q.count,p.count,'Position count differing on '+name);if(ix&&J)assert.deepEqual(J,ix,'Topology differing on '+name);
  // World → neutral local transform makes physical eye retraction and
  // oral-cavity translation part of portable vertex targets too.
  const a=new Float32Array(p.count*3),n=new Float32Array(p.count*3),N=m.geometry.attributes.normal,Q=o.geometry.attributes.normal;
  const matrix=inv.clone().multiply(o.matrixWorld),normalMatrix=new T.Matrix3().getNormalMatrix(matrix);
  for(let j=0;j<p.count;j++){
   v.fromBufferAttribute(q,j).applyMatrix4(matrix);a[j*3]=v.x-p.getX(j);a[j*3+1]=v.y-p.getY(j);a[j*3+2]=v.z-p.getZ(j);
   movement=Math.max(movement,Math.abs(a[j*3]),Math.abs(a[j*3+1]),Math.abs(a[j*3+2]));
   if(N&&Q){v.fromBufferAttribute(Q,j).applyMatrix3(normalMatrix).normalize();n[j*3]=v.x-N.getX(j);n[j*3+1]=v.y-N.getY(j);n[j*3+2]=v.z-N.getZ(j)}
  }delta.push(a);normals.push(n)
 }
 const count=names.get(name)||0;names.set(name,count+1);const ident='semantic_'+String(i).padStart(3,'0')+'_'+name.replace(/[^A-Za-z0-9_]/g,'_');m.name=ident;m.userData.semanticName=name;
 if(movement<1e-8)continue;
 m.geometry.morphTargetsRelative=true;m.geometry.morphAttributes.position=delta.map((a,j)=>{const attr=new T.Float32BufferAttribute(a,3);attr.name=keys[j];return attr});
 // Position-only glTF targets are sufficient for MeshBasic toon line
 // surfaces; the portable GPU recomputes neither topology nor identities.
 // Supply normal differences where normals already exist.
 if(m.geometry.attributes.normal)m.geometry.morphAttributes.normal=normals.map((a,j)=>{const attr=new T.Float32BufferAttribute(a,3);attr.name=keys[j];return attr});
 m.updateMorphTargets();m.morphTargetDictionary=Object.fromEntries(keys.map((k,j)=>[k,j]));m.morphTargetInfluences.fill(0);
 reference.set(ident,{m,delta});manifest.push({node:ident,semanticName:name,vertices:p.count,targets:keys,max_displacement:movement});targets++;
}
assert(targets>8,'Expected skin and eye/eyelid/mouth parts to morph');
const animate=(name,times,weights)=>{
 let tracks=[];for(const [id] of reference)tracks.push(new T.NumberKeyframeTrack(id+'.morphTargetInfluences',times,weights.flat()));
 return new T.AnimationClip(name,times.at(-1),tracks)
};
const zero=[0,0,0,0],half=[1,0,0,0],near=[0,1,0,0],small=[0,0,1,0],wide=[0,0,0,1];
const clips=[animate('Blink',[0,.12,.23,.34,.46],[zero,half,near,half,zero]),animate('Mouth',[0,.18,.34,.5,.68],[zero,small,wide,small,zero])];
// Hair is an optional actual physical role assembly, not a new expression
// target or a camera-facing layer. Attach to the shared head coordinate root.
const hairReference=new Map(),hairDetailReference=new Map();let hairShells=0;
if(process.argv.includes('--layered-hair')){
 if(!defaults.earRetopo)throw Error('Layered hair is validated against --ear-retopo neutral head');
 const {makeLayeredHair}=await import('../../reference/manju/layered-hair.mjs');
 // Face-only sculpt candidates retain the independently frozen hair solid
 // geometry and are collision-checked against the new true head separately.
 const fringeStudy=process.argv.find(x=>x.startsWith('--fringe='))?.split('=')[1]||null,fringeFlow=process.argv.find(x=>x.startsWith('--fringe-flow='))?.split('=')[1]||null,crownForm=process.argv.find(x=>x.startsWith('--crown-form='))?.split('=')[1]||null,fringeTaper=process.argv.find(x=>x.startsWith('--fringe-taper='))?.split('=')[1]||null,glintStudy=process.argv.find(x=>x.startsWith('--glint-study='))?.split('=')[1]||null,frontLockShape=process.argv.includes('--front-lock-shape')?'collar-clear':null,rearReturnShape=process.argv.includes('--rear-return-shape')?'short-return':null;
 const frozenHead=['aperture','faceted'].includes(defaults.eyeSculpt)?makeOrbitalBust({...defaults,cheekStudy:false,jawStudy:false,neckToneStudy:false,jawInkStudy:false,eyeSculpt:true,eyeInkStudy:false,earLobeStudy:false,earInkStudy:false,clothes:false}).root.children.find(x=>x.name==='head').geometry:null;
 const frozenSideHead=defaults.cheekStudy?makeOrbitalBust({...defaults,cheekStudy:false,jawStudy:false,neckToneStudy:false,jawInkStudy:false,clothes:false}).root.children.find(x=>x.name==='head').geometry:null;
 const L=(defaults.faceSculpt||defaults.eyeSculpt)&&!['observed43','observed44','observed45','observed47','observed48','observed51','observed52','observed53','observed54','observed55','observed56','observed57','observed65' ,'observed67'].includes(fringeStudy)?makeLayeredHair({fringeStudy,fringeFlow,crownForm,fringeTaper,glintStudy,frontLockShape,rearReturnShape}):makeLayeredHair({fringeStudy,fringeFlow,crownForm,fringeTaper,glintStudy,frontLockShape,rearReturnShape,headGeometry:frozenHead??neutral.find(x=>x.userData.semanticName==='head').geometry,garmentRoot:source,sideHeadGeometry:frozenSideHead,poseHeads:!frozenHead&&['observed47','observed48','observed51','observed52','observed53','observed54','observed55','observed56','observed57','observed65' ,'observed67'].includes(fringeStudy)?poses.map(r=>r.children.find(x=>x.name==='head'||x.userData.semanticName==='head').geometry):null});
 for(const [i,h] of L.records.entries()){
  const name='hair_'+String(i).padStart(2,'0')+'_'+h.name.replace(/[^A-Za-z0-9_]/g,'_');h.mesh.name=name;hairReference.set(name,h.mesh.geometry);
 }
 let i=0;L.root.traverse(o=>{if(o.isMesh&&!hairReference.has(o.name))o.name='hair_detail_'+String(i++).padStart(3,'0')});
 hairShells=bakePortableBackfaces(L.root);
 L.root.traverse(o=>{if(o.isMesh&&!hairReference.has(o.name))hairDetailReference.set(o.name,o)});
 source.add(L.root);
}
const scene=new T.Scene();source.name='Animaker_Manju_Semantic';scene.add(source);
const glb=await new GLTFExporter().parseAsync(scene,{binary:true,animations:clips,onlyVisible:true});
const loaded=await new GLTFLoader().parseAsync(glb,'');let matched=0,max=0;loaded.scene.traverse(o=>{
 const d=reference.get(o.name);if(!d)return;matched++;assert.deepEqual(Object.keys(o.morphTargetDictionary).sort(),keys.slice().sort());assert.equal(o.morphTargetInfluences.length,4);
 assert.deepEqual(o.geometry.index?.array,d.m.geometry.index?.array);assert.deepEqual(o.geometry.attributes.position.array,d.m.geometry.attributes.position.array);
 for(let j=0;j<4;j++){const a=o.geometry.morphAttributes.position[o.morphTargetDictionary[keys[j]]].array,b=d.delta[j];assert.deepEqual(a,b);for(let k=0;k<a.length;k++)max=Math.max(max,Math.abs(a[k]-b[k]))}
});
let hairReadback=0;loaded.scene.traverse(o=>{
 const g=hairReference.get(o.name);if(!g)return;
 assert.deepEqual(o.geometry.attributes.position.array,g.attributes.position.array);
 assert.deepEqual(Array.from(o.geometry.index.array),Array.from(g.index.array));
 assert.deepEqual(o.geometry.attributes.color.array,g.attributes.color.array);assert.deepEqual(o.geometry.attributes.uv.array,g.attributes.uv.array);
 hairReadback++;
});assert.equal(hairReadback,hairReference.size);
let hairDetails=0;loaded.scene.traverse(o=>{
 const src=hairDetailReference.get(o.name);if(!src)return;
 assert.deepEqual(o.geometry.attributes.position.array,src.geometry.attributes.position.array);
 assert.deepEqual(o.geometry.index?Array.from(o.geometry.index.array):null,src.geometry.index?Array.from(src.geometry.index.array):null);if(src.geometry.attributes.uv)assert.deepEqual(o.geometry.attributes.uv.array,src.geometry.attributes.uv.array);
 for(const c of ['r','g','b'])assert(Math.abs(o.material.color[c]-src.material.color[c])<1e-6);
 assert.equal(o.material.side,src.material.side);hairDetails++;
});assert.equal(hairDetails,hairDetailReference.size);
assert.equal(matched,targets);assert.equal(loaded.animations.length,2);assert.deepEqual(loaded.animations.map(a=>a.name).sort(),['Blink','Mouth']);
const mixer=new T.AnimationMixer(loaded.scene);const blink=mixer.clipAction(loaded.animations.find(x=>x.name==='Blink'));blink.play();mixer.setTime(.23);let driven=0;loaded.scene.traverse(o=>{if(reference.has(o.name)&&o.morphTargetInfluences[o.morphTargetDictionary.blinkNear]>.95)driven++});assert.equal(driven,targets,'Actual standard animation mixer did not drive all target meshes');
const header=new DataView(glb);const jsonLen=header.getUint32(12,true),json=JSON.parse(new TextDecoder().decode(new Uint8Array(glb,20,jsonLen)));const count=json.meshes.flatMap(m=>m.primitives).filter(p=>p.targets?.length===4).length;assert.equal(count,targets);
await writeFile(join(path,'semantic-rig.glb'),Buffer.from(glb));await writeFile(join(path,'morph-manifest.json'),JSON.stringify({targets:keys,meshes:manifest,affected_mesh_count:targets,exported_primitives_with_targets:count,backside_shells_converted:portableShells,animations:loaded.animations.map(a=>({name:a.name,duration:a.duration,tracks:a.tracks.length})),max_position_delta_readback_error:max,mixer_driven_count:driven,glb_bytes:glb.byteLength,physical_hair_meshes:hairReference.size,exact_hair_geometry_readback:hairReadback,hair_outline_shells_baked:hairShells,exact_hair_detail_readback:hairDetails},null,2));
console.log({targets:keys,meshes:targets,animation:loaded.animations.map(a=>a.name),max_position_delta_readback_error:max,mixer_driven:driven,backside_shells_converted:portableShells,bytes:glb.byteLength,physical_hair:hairReadback,hair_shells:hairShells,hair_details:hairDetails})
