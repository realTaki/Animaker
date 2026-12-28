import * as T from 'three';
import {skeleton} from './tasks/willow/pose/bones';
import {buildRig,kneeChains} from './tasks/willow/pose/rig';
import {figureOf,flesh,rim} from './tasks/willow/model/figure';
import {carve} from './base/model/form';
import {Patterns,V,mix} from './base/garments/pattern';
import {buildHands} from './tasks/willow/model/hands';
import {Sculpt} from './base/model/sculpt';
import {willow as W} from './tasks/willow/profile/wardrobe';
import fs from 'node:fs';
import crypto from 'node:crypto';
const start=performance.now();
const {root,bones}=skeleton();
const rig=buildRig(root,bones,kneeChains()),fig=figureOf(rig),P=new Patterns(root,rig);
const f=flesh(rig,fig);const skin=(p,add)=>f(p.x,p.y,p.z,add);
// Exact production Willow wardrobe.ts lines 60-66 and 103-106.
const shoulders=await carve((x,y,z)=>Math.max(fig.body(x,y,z),1.186-y,y-1.458),V(-.56,1.175,-.163),V(.56,1.465,.194),.0057);
const S=P.stamp('Shoulders and nape',shoulders,W.palette.skin,skin);
const hands=new Sculpt(rig.segments);await buildHands(rig,hands);
const H=P.skin('Hands - articulated fingers',hands.geometry(true),W.palette.skin);
const legs=[];
for(const sideNum of [1,-1]){
 const tag=sideNum>0?'l':'r', ids=['foot','calf','thigh','pelvis'].map(n=>P.joint(n==='pelvis'?n:n+'_'+tag));
 const smooth=(a,b,v)=>{const t=Math.max(0,Math.min(1,(v-a)/(b-a)));return t*t*(3-2*t)};
 const lg=(p,add)=>{const a=smooth(.085,.151,p.y), b=smooth(.467,.552,p.y),c=smooth(.837,.921,p.y);[1-a,a-b,b-c,c].forEach((w,i)=>add(ids[i],Math.max(0,w)));};
 legs.push(P.surface('Bare leg '+tag,36,44,(u,v)=>fig.leg(sideNum,mix(.425,W.shorts.hem+.035,v),u*Math.PI*2,0),W.palette.skin,lg,true,0));
}
const input=process.argv[2]; if(!input)throw Error('Provide the exact historical local Willow GLB'); const raw=fs.readFileSync(input); if(crypto.createHash('sha256').update(raw).digest('hex')!=='3a81d9959714a92691ab2fdb69aae35304d35587ec9a7019f0e108cb8414d751')throw Error('Wrong historical source GLB'); const n=raw.readUInt32LE(12),j=JSON.parse(raw.subarray(20,20+n).toString()),b=raw.subarray(28+n);
function acc(i){const a=j.accessors[i],v=j.bufferViews[a.bufferView],C={SCALAR:1,VEC2:2,VEC3:3,VEC4:4}[a.type],TYP={5126:Float32Array,5123:Uint16Array,5125:Uint32Array,5121:Uint8Array}[a.componentType];if(v.byteStride && v.byteStride!==C*TYP.BYTES_PER_ELEMENT)throw Error('strided');const s=b.subarray((v.byteOffset||0)+(a.byteOffset||0),(v.byteOffset||0)+(a.byteOffset||0)+a.count*C*TYP.BYTES_PER_ELEMENT);return new TYP(s.buffer,s.byteOffset,s.byteLength/TYP.BYTES_PER_ELEMENT);}
function check(m){const node=j.nodes.find(n=>n.name===m.name),pr=j.meshes[node.mesh].primitives[0],g=m.geometry,a=g.getAttribute('position').array,ix=g.index.array,w=g.getAttribute('skinWeight').array,k=g.getAttribute('skinIndex').array;
 const A=acc(pr.attributes.POSITION),I=acc(pr.indices),Q=acc(pr.attributes.WEIGHTS_0),K=acc(pr.attributes.JOINTS_0),oldJointNames=j.skins[node.skin].joints.map(i=>j.nodes[i].name);
 function stats(x,y){if(x.length!==y.length)return {sizes:[x.length,y.length]};let max=0,diff=0;for(let i=0;i<x.length;i++){let s=Math.abs(x[i]-y[i]);if(s)diff++;max=Math.max(max,s)}return {max,diff};}
 let Wmax=0, Jdiff=0, sums=0,active=new Set(), activeOld=new Set();
 for(let i=0;i<w.length;i+=4){
  let x=new Map(),y=new Map(),sw=0;for(let p=0;p<4;p++){let z=i+p;sw+=w[z];if(w[z]>0){let name=rig.joints[k[z]].name; x.set(name,(x.get(name)||0)+w[z]);active.add(name);}if(Q[z]>0){let name=oldJointNames[K[z]];y.set(name,(y.get(name)||0)+Q[z]);activeOld.add(name);}}sums=Math.max(sums,Math.abs(sw-1));for(let name of new Set([...x.keys(),...y.keys()])){const d=Math.abs((x.get(name)||0)-(y.get(name)||0));Wmax=Math.max(Wmax,d);if(d>.000001)Jdiff++;}
 }
 return {name:m.name,V:a.length/3,T:ix.length/3,sourceV:A.length/3,sourceT:I.length/3,position:stats(a,A),index:stats(ix,I),maxWeightSumError:sums,maxWeightNameDifference:Wmax,namedWeightDiffOver1e6:Jdiff,active:active.size,activeOld:activeOld.size,fixedNewPositionSHA:crypto.createHash('sha256').update(Buffer.from(a.buffer,a.byteOffset,a.byteLength)).digest('hex')};}
console.log(JSON.stringify({scope:'Exact current shared body functions, same historical Willow role params; old source node readback; head and garments other than 2 bare legs not built.',role:'old Willow',seconds:(performance.now()-start)/1000,fixedProfileStations:{torso:[.9000,1.135,1.310].map(y=>({y,bodyHalfWidth:rim(Math.PI/2,y,0).x,fore:rim(0,y,0).z,back:rim(Math.PI,y,0).z})),leg:[.16,.42,.512,.81].map(y=>({y,width:fig.leg(1,y,Math.PI/2,0).x-fig.leg(1,y,-Math.PI/2,0).x,depth:fig.leg(1,y,0,0).z-fig.leg(1,y,Math.PI,0).z}))},actual:[S,H,...legs].map(check)},null,2))
