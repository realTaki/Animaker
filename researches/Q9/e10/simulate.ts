import * as T from 'three';
import {makeWillow} from 'willow-model';
import {wardrobeMotion} from 'willow-demo';
import {writeFileSync,readFileSync,mkdirSync} from 'node:fs';
import {join} from 'node:path';
import {rawGLB,sha,json} from './glb.mjs';
import {makePacket,applyProjection,segpoint} from './projection.mjs';
import assert from 'node:assert/strict';
const cfg=JSON.parse(readFileSync(process.argv[2],'utf8')),src=rawGLB(process.argv[3]),out=process.argv[4];
assert.equal(src.sha256,cfg.source_sha256);mkdirSync(out,{recursive:false});
const timer=performance.now();
const {root,rig}=await makeWillow(),native=wardrobeMotion(root,rig),bones=rig.bones;
const head=bones.get('Head')!, chains=root.userData.hairChains;
assert.equal(chains.length,17);const hBones=chains.map((c:any)=>Array.from({length:5},(_,j)=>bones.get(c.name+'_'+j)!));assert(hBones.flat().every(Boolean));
const nativeMeshes=new Map<string,T.SkinnedMesh>();root.traverse(o=>{if(o instanceof T.SkinnedMesh){assert(!nativeMeshes.has(o.name));nativeMeshes.set(o.name,o);}});
const attrs={POSITION:'position',NORMAL:'normal',TEXCOORD_0:'uv',JOINTS_0:'skinIndex',WEIGHTS_0:'skinWeight',COLOR_0:'color'};
let meshes=0,att=0,attBad:any[]=[],normalizedByExporter:any[]=[];
for(const n of src.doc.nodes){if(n.mesh===undefined)continue;
 const m=nativeMeshes.get(n.name)!;assert(m,'native node '+n.name);const pr=src.doc.meshes[n.mesh].primitives;assert.equal(pr.length,1);const p=pr[0];meshes++;
 for(const [k,ai]of Object.entries(p.attributes)){
  const prop=(attrs as any)[k];assert(prop,'unexpected '+k);let a=m.geometry.getAttribute(prop);const b=src.accessor(ai);
  assert(a&&a.array.length===b.length);
  // Pinned Three.js r179 GLTFExporter.isNormalizedNormalAttribute and
  // createNormalizedNormalAttribute (L827-884): check *exported* attribute.
  // Zero triples become +X; all nonzero triples normalize only when any
  // source length differs from 1 by >0.0005. No geometry/model change.
  if(k==='NORMAL'){
   const vn=new T.Vector3();let needs=false,zeros=0;
   for(let i=0;i<a.count;i++)if(Math.abs(vn.fromBufferAttribute(a,i).length()-1)>0.0005){needs=true;break;}
   if(needs){
    a=a.clone();for(let i=0;i<a.count;i++){
     vn.fromBufferAttribute(a,i);if(vn.x===0&&vn.y===0&&vn.z===0){vn.setX(1);zeros++;}else vn.normalize();a.setXYZ(i,vn.x,vn.y,vn.z);
    }
    normalizedByExporter.push({mesh:n.name,zero_triples_repaired:zeros});
   }
  }
  let dif=0,mx=0;for(let i=0;i<b.length;i++){const d=Math.abs(Number(a.array[i])-Number(b[i]));if(d>0){dif++;mx=Math.max(mx,d);}}
  att++;if(dif)attBad.push({mesh:n.name,attribute:k,number:dif,max:mx});
 }
 const actualI=src.accessor(p.indices);assert.equal(m.geometry.index!.array.length,actualI.length);assert(m.geometry.index!.array.every((x,i)=>x===actualI[i]),'index mismatch '+n.name);
}
assert.equal(meshes,215);
const clip=src.clip(cfg.clip), tracks=clip.channels.map((c:any)=>{const s=clip.samplers[c.sampler],name=src.names[c.target.node],target=c.target.path,o=c.target.node===0?root:bones.get(name);
 assert(o, name);const isrot=target==='rotation';assert(isrot||target==='translation');const a=src.accessor(s.input),b=src.accessor(s.output);
 assert.equal(a.length,151);assert.equal(b.length,151*(isrot?4:3));for(let i=0;i<151;i++)assert(Math.abs(a[i]-i/30)<3e-7);
 return {name,target,o,output:s.output,values:b,isrot,selected:/^hairstrand\d+_[0-3]$/.test(name)&&isrot};
});
assert.equal(tracks.length,200);assert.equal(new Set(tracks.map((t:any)=>t.output)).size,200);assert.equal(tracks.filter((t:any)=>t.selected).length,68);
const nativeQuat=()=>tracks.map((t:any)=>t.isrot?t.o.quaternion.toArray():t.o.position.toArray());
let maxQ=0,maxP=0,maxBitDiff=0;
native.reset(0);
for(let i=0;i<=150;i++){
 native.advance(i/30,0);const p=nativeQuat();tracks.forEach((t:any,j:number)=>{
  let q=p[j],n=q.length,b=Array.from(t.values.subarray(i*n,(i+1)*n))as number[];
  const sign=t.isrot&&q.reduce((s:number,x:number,k:number)=>s+x*b[k],0)<0?-1:1;
  for(let k=0;k<n;k++){const qi=Math.fround(q[k]*sign),d=Math.abs(qi-b[k]);if(d)maxBitDiff++;
   if(t.isrot)maxQ=Math.max(maxQ,d);else maxP=Math.max(maxP,d);}
 });
}
const nativeExact=maxQ<=cfg.gates.native_track_max_quaternion_component_equivalence&&maxP<=cfg.gates.native_track_max_translation_m&&attBad.length===0;
const pre={source:src.sha256,meshes,attributes_checked:att,attribute_differences:attBad,exact_r179_exporter_normalization:normalizedByExporter,indices_all_exact:true,tracks:tracks.length,selected_joint_tracks:tracks.filter((t:any)=>t.selected).length,all_151_native_keyframes_checked:true,max_quaternion_component_sign_equiv:maxQ,max_translation_m:maxP,quaternion_translation_scalar_differences:maxBitDiff,native_source_validation:nativeExact,wind_eligible:nativeExact,timing_seconds:(performance.now()-timer)/1000};
json(join(out,'native-verification.json'),pre);console.log('native verification',JSON.stringify(pre));assert(nativeExact,'Native source/GLB round-trip failed; no candidate or winds evaluated');
native.reset(0);root.updateMatrixWorld(true);
const v=new T.Vector3(),q0=new T.Quaternion();
function points(){return Float64Array.from(hBones.flatMap((ch:any[])=>ch.flatMap(b=>b.getWorldPosition(v).toArray())))}
function posed(m:T.SkinnedMesh,i:number){m.getVertexPosition(i,v);return v.applyMatrix4(m.matrixWorld).toArray();}
const rest=points(),radii:number[]=[],subjects:any[]=[];
for(let c=0;c<17;c++){
 const m=[...nativeMeshes.values()].find(m=>{
  if(!m.name.endsWith(' solid'))return false;
  const w=m.geometry.getAttribute('skinWeight'),ji=m.geometry.getAttribute('skinIndex');
  for(let i=0;i<w.count;i++)for(let k=0;k<4;k++)if(w.getComponent(i,k)>0&&m.skeleton.bones[ji.getComponent(i,k)].name===chains[c].name+'_0')return true;
  return false;
 })!;assert(m);assert.equal(m.geometry.attributes.position.count,1256);assert.equal(m.geometry.index!.count/3,2508);
 const uv=m.geometry.attributes.uv,st=cfg.native_stations.map((t:number)=>Math.round(t*56)/56);
 let rr=[];
 for(let j=0;j<4;j++){
  let r=0,n=0;for(let i=0;i<uv.count;i++){const t=uv.getY(i);if(t<st[j]-1e-6||t>st[j+1]+1e-6)continue;const p=posed(m,i);r=Math.max(r,segpoint(rest,15*c+3*j,15*c+3*j+3,p)[4]);n++;}
  assert(n>0&&Number.isFinite(r)&&r>0);radii.push(r);rr.push({radius_m:r,actual_ring_vertices:n});
 }
 subjects.push({chain:chains[c].name,solid:m.name,front:chains[c].front,segments:rr});
}
const gaps=Math.max(...radii)+cfg.proxy.radius_m+cfg.proxy.neighbor_rest_extra_m,lo=[Infinity,Infinity,Infinity],hi=[-Infinity,-Infinity,-Infinity];
for(let i=0;i<rest.length;i++) {const k=i%3;lo[k]=Math.min(lo[k],rest[i]-gaps);hi[k]=Math.max(hi[k],rest[i]+gaps);}
let proxy:any[]=[];const vox=cfg.proxy.voxel_m;
for(const name of cfg.proxy.garment_names){
 const m=nativeMeshes.get(name)!;assert(m,name);const n=m.geometry.attributes.position.count,ind=m.geometry.index;
 let outer=m.geometry.userData.outerCount;let ids=outer?Array.from(new Set(Array.from(ind!.array.slice(0,outer)))).sort((a,b)=>a-b):Array.from({length:n},(_,i)=>i);
 const cells=new Set<string>();for(const i of ids){const p=posed(m,i);if(p.some((x,k)=>x<lo[k]||x>hi[k]))continue;
  const key=p.map(x=>Math.floor(x/vox)).join(',');if(cells.has(key))continue;cells.add(key);proxy.push({m,i,rest:p,name});
 }
}
const proxyCandidates=proxy.length;
assert(proxyCandidates>0);
if(proxyCandidates>cfg.proxy.max_points){
 const full=proxy;proxy=Array.from({length:cfg.proxy.max_points},(_,i)=>full[Math.floor((i+.5)*full.length/cfg.proxy.max_points)]);
}
assert(proxy.length<=cfg.proxy.max_points&&new Set(proxy.map(p=>p.name)).size===cfg.proxy.garment_names.length,'fixed proxy cap coverage');
const packet=makePacket(rest,radii,proxy.map(p=>p.rest),cfg,chains.map((c:any)=>c.front));
const packetData={source_sha256:src.sha256,subjects,rest:Array.from(rest),proxy:proxy.map(({i,rest:p,name})=>({name,vertex:i,rest:p})),proxy_representatives_before_cap:proxyCandidates,pair_count:packet.pairs.length,garment_constraints:packet.garments.length,pairs:packet.pairs,garments:packet.garments,len:packet.len,caps:packet.caps};
json(join(out,'private-proxy-packet.json'),packetData);const packetSha=sha(readFileSync(join(out,'private-proxy-packet.json')));
console.log('proxy points',proxy.length,'pairs',packet.pairs.length,packet.garments.length);
const residual=new Float64Array(rest.length),decay=2**(-1/(120*cfg.projection.residual_half_life_s));
const wq=new T.Quaternion(),baseQ=new T.Quaternion(),rot=new T.Quaternion(),inv=new T.Quaternion(),dA=new T.Vector3(),dB=new T.Vector3(),rV=new T.Vector3();
const timeClip=(wind:number,repeat=false)=>{
 native.reset(wind);residual.fill(0);const samplesA=tracks.map((t:any)=>new Float32Array(t.values.length)),samplesB=tracks.map((t:any)=>new Float32Array(t.values.length));let active=0,steps=0,maxPen=0,maxResidual=0,maxLengthDelta=0,maxDirection=0,tmA=0,tmB=0;
 for(let k=0;k<=600;k++){
  let start=performance.now();native.advance(k/120,wind);root.updateMatrixWorld(true);const a=points();let t1=performance.now();tmA+=t1-start;
  if(k%4===0)nativeQuat().forEach((q,i)=>samplesA[i].set(q,k/4*q.length));
  const saved=hBones.map((ch:any[])=>ch.slice(0,4).map(b=>b.quaternion.clone()));
  if(k>0){
   head.getWorldQuaternion(wq);inv.copy(wq).invert();const init=a.slice();
   for(let j=0;j<residual.length;j+=3){rV.set(residual[j],residual[j+1],residual[j+2]).applyQuaternion(wq).multiplyScalar(decay);init[j]+=rV.x;init[j+1]+=rV.y;init[j+2]+=rV.z;}
   const cloth=proxy.map(p=>posed(p.m,p.i)),z=applyProjection(a,init,packet,cloth,cfg.projection.sweeps);active+=z.active;maxPen=Math.max(maxPen,z.maxPen);if(z.active)steps++;
   // Preserve original native world twist; the least-angle swing aligns
   // actual joint directions with the fixed-length projected segment.
   // Capture each native orientation before modifying any parent.
   const world=hBones.map((ch:any[])=>ch.slice(0,4).map(b=>b.getWorldQuaternion(new T.Quaternion())));
   for(let c=0;c<17;c++)for(let j=0;j<4;j++){
    const i=15*c+3*j,bb=hBones[c][j];dA.fromArray(a,i+3).sub(rV.fromArray(a,i)).normalize();dB.fromArray(z.p,i+3).sub(rV.fromArray(z.p,i)).normalize();
    maxDirection=Math.max(maxDirection,dA.angleTo(dB));
    if(dA.distanceToSquared(dB)<1e-28)rot.identity();else rot.setFromUnitVectors(dA,dB);
    baseQ.copy(rot).multiply(world[c][j]);bb.parent!.getWorldQuaternion(q0);bb.quaternion.copy(q0.invert().multiply(baseQ));bb.updateMatrixWorld(true);
   }
   const p=points();
   for(let c=0;c<17;c++)for(let j=0;j<4;j++){const i=15*c+3*j;maxLengthDelta=Math.max(maxLengthDelta,Math.abs(Math.hypot(p[i+3]-p[i],p[i+4]-p[i+1],p[i+5]-p[i+2])-packet.len[c*4+j]));}
   head.getWorldQuaternion(wq);inv.copy(wq).invert();
   for(let i=0;i<p.length;i+=3){rV.set(p[i]-a[i],p[i+1]-a[i+1],p[i+2]-a[i+2]);maxResidual=Math.max(maxResidual,rV.length());rV.applyQuaternion(inv);rV.toArray(residual,i);}
  }
  if(k%4===0)nativeQuat().forEach((q,i)=>samplesB[i].set(q,k/4*q.length));
  for(let c=0;c<17;c++)for(let j=0;j<4;j++)hBones[c][j].quaternion.copy(saved[c][j]);
  root.updateMatrixWorld(true);tmB+=performance.now()-t1;
 }
 // Write exact ordinary GLB: original document and all buffer bytes,
 // except the original clip output accessors, never re-export geometry.
 function makeBinary(arm:'A'|'B'){
  const raw=Buffer.from(src.raw),inputs=arm==='A'?samplesA:samplesB;for(let i=0;i<tracks.length;i++){
   const t=tracks[i];if(wind===0&&(!t.selected||arm==='A'))continue;
   src.accessor(t.output,raw).set(inputs[i]);
  }return raw;
 }
 const A=makeBinary('A'),B=makeBinary('B'),id=wind===0?'z0':wind>0?'p3':'m3';
 const ret={id,wind,actual_A_sha256:sha(A),actual_B_sha256:sha(B),projection_active_updates:active,steps_with_violations:steps,max_proxy_penetration_m:maxPen,max_correction_m:maxResidual,max_length_error_m:maxLengthDelta,max_direction_deg:maxDirection*180/Math.PI,simulation_steps:600,timing_a_ms:tmA,timing_b_additional_ms:tmB,body_clip_outputs_unchanged_A_B_except_selected:tracks.every((t:any,i:number)=>t.selected||samplesA[i].every((v,j)=>v===samplesB[i][j]))};
 assert(ret.body_clip_outputs_unchanged_A_B_except_selected);if(!repeat){writeFileSync(join(out,id+'-A.glb'),A);writeFileSync(join(out,id+'-B.glb'),B);}
 console.log('motion candidate',JSON.stringify(ret),repeat?'deterministic repeat':'');return ret;
};
let rows=[];
for(const w of cfg.wind_m_s){
 const x=timeClip(w),y=timeClip(w,true);
 assert(x.actual_A_sha256===y.actual_A_sha256&&x.actual_B_sha256===y.actual_B_sha256,'nonrepeat');
 rows.push({...x,exact_deterministic_replay:true,repeat_timing_a_ms:y.timing_a_ms,repeat_timing_b_additional_ms:y.timing_b_additional_ms});
}
const receipt={source_sha256:src.sha256,native_verification_sha256:sha(readFileSync(join(out,'native-verification.json'))),private_proxy_packet_sha256:packetSha,proxy_count:proxy.length,proxy_representatives_before_cap:proxyCandidates,segment_pairs:packet.pairs.length,garment_constraints:packet.garments.length,subject_names:subjects.map(x=>x.solid),conditions:rows,seconds:(performance.now()-timer)/1000};
json(join(out,'freeze.json'),receipt);
