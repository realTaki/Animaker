import assert from 'node:assert/strict';
import { Bone, Color, Matrix4, Quaternion, Vector3, type BufferGeometry } from 'three';
import { buildHands,type HandProfile } from '../../base/model/hand';
import type {Rig} from '../../base/rig/humanoid';
import {Sculpt} from '../../base/model/sculpt';

// Synthetic dimensions chosen solely for the regression, no reference role.
const fingers=['index','middle','ring','pinky','thumb'];
const girth=[[.007,.006,.005,.003],[.007,.006,.005,.003],[.007,.006,.005,.003],[.006,.005,.004,.003],[.012,.008,.007,.004]];
const flat=[
 [[.058,0,.020],[.090,0,.020],[.113,0,.020],[.132,0,.020]],
 [[.060,0,.007],[.100,0,.007],[.125,0,.007],[.144,0,.007]],
 [[.059,0,-.007],[.094,0,-.007],[.117,0,-.007],[.136,0,-.007]],
 [[.054,0,-.020],[.082,0,-.021],[.100,0,-.021],[.116,0,-.021]],
 [[.018,-.005,.014],[.043,-.017,.029],[.065,-.025,.040],[.081,-.029,.044]]
];
const neutral=()=>flat.map(()=>Array.from({length:3},()=>new Quaternion()));
const palm=[[-.06,.022,.020,0,0],[-.035,.021,.018,0,0],[0,.020,.015,0,0],[.024,.024,.013,0,0],[.048,.027,.011,0,0],[.066,.025,.006,0,0],[.075,.020,.0027,0,0]];
function fixture():Rig{
 const root=new Bone();root.name='root';const joints=[root],bones=new Map([[root.name,root]]);
 function add(name:string,above:Bone,p:Vector3){
   const b=new Bone();b.name=name;above.add(b);root.updateMatrixWorld(true);b.position.copy(above.worldToLocal(p.clone()));root.updateMatrixWorld(true);joints.push(b);bones.set(name,b);return b;
 }
 for(const [sgn,t] of [[1,'l'],[-1,'r']] as const){
   const wrist=new Vector3(.22*sgn,0,0),fore=add('lowerarm_'+t,root,new Vector3(.1*sgn,0,0)),hand=add('hand_'+t,fore,wrist);
   for(let f=0;f<fingers.length;f++){let b=hand;for(let k=0;k<3;k++){const a=flat[f][k];b=add(fingers[f]+'_0'+(k+1)+'_'+t,b,wrist.clone().add(new Vector3(a[0]*sgn,a[1],a[2])));}}
 }
 root.updateMatrixWorld(true);
 const id=new Map(joints.map((b,i)=>[b.name,i]));
 return {root,bones,joints,id,grips:[neutral(),neutral()],flat:new Map(),inverses:joints.map(b=>b.matrixWorld.clone().invert()),segments:joints.map(()=>({ax:0,ay:0,az:0,bx:0,by:0,bz:0}))};
}
const basic:HandProfile={palm,girth,fingers,joints:()=>flat.map(row=>row.map(v=>new Vector3(...v))),restPose:neutral,armsDown:0,cuff:.053,hemRadius:.0017,hemWidth:.005,
 color:new Color('#765247'),sheet:()=>-1,paint:(v)=>{v.a=.4}};
async function bake(p:HandProfile){
 const rig=fixture(),s=new Sculpt(rig.segments);
 await buildHands(rig,s,p);const g=s.geometry(true);
 const weights=g.getAttribute('skinWeight'),idx=g.getAttribute('skinIndex');
 for(let i=0;i<weights.count;i++){
   let sum=0;for(let j=0;j<4;j++){sum+=weights.getComponent(i,j);assert(idx.getComponent(i,j)<rig.joints.length)}
   assert(Math.abs(sum-1)<2e-5);
 }
 g.computeBoundingBox();return {g,world:rig.joints.map(b=>b.matrixWorld.elements.slice())};
}
const original=await bake(basic),wider=await bake({...basic,palm:palm.map(([x,w,t,z,y])=>[x,w*1.45,t,z,y])}),recolored=await bake({...basic,color:new Color('#de985e')});
const same=(a:BufferGeometry,b:BufferGeometry,k:string)=>assert.deepEqual(a.getAttribute(k).array,b.getAttribute(k).array,k);
assert.deepEqual(original.world,wider.world);assert.deepEqual(original.world,recolored.world);
function palmSpan(g:BufferGeometry){
 const a=g.getAttribute('position');let lo=Infinity,hi=-Infinity;
 for(let i=0;i<a.count;i++){const x=Math.abs(a.getX(i));if(x>.235&&x<.26){lo=Math.min(lo,a.getZ(i));hi=Math.max(hi,a.getZ(i));}}
 return hi-lo;
}
const before=palmSpan(original.g),after=palmSpan(wider.g);
console.log('Synthetic palm section width (metres)',{before,after});
assert(after-before>.003,'palm dimension changed actual geometry');
for(const k of ['position','normal','skinIndex','skinWeight'])same(original.g,recolored.g,k);
assert.deepEqual(original.g.index!.array,recolored.g.index!.array);
assert.notDeepEqual(original.g.getAttribute('color').array,recolored.g.getAttribute('color').array);
console.log('Shared hand fixture passed: independent palm geometry and material; same bind skeleton; normalized weights');
