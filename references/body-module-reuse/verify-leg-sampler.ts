/** Portable exact-input adapter of the existing post-only Willow sampler equivalence verifier.
 * No new profile fit, no writes to source/native GLBs, no rendering or pose rerun.
 * Args: OLD_WILLOW.glb FIT.json A.glb B.glb (the four exact historical artifacts).
 */
import {createBody} from '../../base/model/body';
import {sampleBodyLeg} from '../../base/model/body-leg-sampler';
import {bodyProfile} from '../../tasks/willow/profile/body';
import {skeleton} from '../../tasks/willow/pose/bones';
import {buildRig,kneeChains} from '../../tasks/willow/pose/rig';
import {willow} from '../../tasks/willow/profile/wardrobe';
import fs from 'node:fs';
import {createHash} from 'node:crypto';
const args=process.argv.slice(2);
const expected=[
 '3a81d9959714a92691ab2fdb69aae35304d35587ec9a7019f0e108cb8414d751',
 'c2d6fdaaf2d6d4fa222ff822b031e520ae2727f053edace052bdf13e69990acd',
 '6a36b05d11b04711ebf10b15f279b6dd0286138879b1c56c54327d6eb63d8326',
 '1b041f29e07912f61dbb8c2a8337e2854e0eedecf2f4a58c9b70f9d9e56a4fbf'
];
if(args.length!==4)throw Error('Usage: OLD_WILLOW.glb FIT.json A.glb B.glb');
for(let i=0;i<args.length;i++){
  if(createHash('sha256').update(fs.readFileSync(args[i])).digest('hex')!==expected[i])
    throw Error('Historical input hash mismatch at argument '+(i+1));
}
const pt=JSON.parse(fs.readFileSync(args[1],'utf8')).fittedLeg;
function read(path){
 const raw=fs.readFileSync(path),n=raw.readUInt32LE(12),d=JSON.parse(raw.subarray(20,20+n).toString()),b=raw.subarray(28+n);
 return name=>{
   const node=d.nodes.find(n=>n.name===name),p=d.meshes[node.mesh].primitives[0];
   function get(i){
      const a=d.accessors[i],v=d.bufferViews[a.bufferView],w={SCALAR:1,VEC3:3,VEC4:4}[a.type],
       T={5126:Float32Array,5123:Uint16Array,5125:Uint32Array}[a.componentType];
      const off=(v.byteOffset||0)+(a.byteOffset||0);
      return new T(b.buffer,b.byteOffset+off,a.count*w);
   }
   return {P:get(p.attributes.POSITION),N:get(p.attributes.NORMAL),J:get(p.attributes.JOINTS_0),W:get(p.attributes.WEIGHTS_0),I:get(p.indices)};
 };
}
const old=read(args[0]),A=read(args[2]),B=read(args[3]);
const {root,bones}=skeleton(),r=buildRig(root,bones,kneeChains()),f=createBody({...bodyProfile,leg:pt}).figureOf(r),oldFig=createBody(bodyProfile).figureOf(r),same=(a,b)=>a.length===b.length&&a.every((x,i)=>x===b[i]);
const out=[];
for(const side of [1,-1] as const){
 const n='Bare leg '+(side===1?'l':'r'),o=old(n),ref={radial:36,longitudinal:44,position:o.P,normal:o.N};
 const oldS=sampleBodyLeg(oldFig,side,.425,willow.shorts.hem+.035).stamp;
 if(!same(Float32Array.from(oldS.position),o.P)||!same(oldS.index,o.I))throw Error('default changed');
 for(const [arm,long,fn] of [['A',44,A],['B',22,B]] as const){
   const {stamp,sourceIndex}=sampleBodyLeg(f,side,.425,willow.shorts.hem+.035,0,{longitudinal:long},ref),v=fn(n);
   if(!same(Float32Array.from(stamp.position),v.P)||!same(Float32Array.from(stamp.normal),v.N)||!same(stamp.index,v.I))throw Error('frozen geometry mismatch');
   if(!sourceIndex?.every((i,k)=>same(o.J.slice(i*4,i*4+4),v.J.slice(k*4,k*4+4))&&same(o.W.slice(i*4,i*4+4),v.W.slice(k*4,k*4+4))))throw Error('mapping mismatch');
   out.push({name:n,arm,defaultOriginalP_I_exact:true,frozenP_N_I_exact:true,nativeWeightsJointMapExact:true,V:stamp.position.length/3,T:stamp.index.length/3});
 }
}
console.log(JSON.stringify({scope:'Post-only adapter equivalence; no refit, no scoring or new artifact',rows:out},null,2));
