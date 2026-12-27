import assert from 'node:assert/strict';
import {Bone,Vector3} from 'three';
import {createBody,type BodyProfile} from '../../base/model/body';
import type {Rig} from '../../base/rig/humanoid';
import {carve} from '../../base/model/form';
import {Load} from '../../base/model/weights';

// Invented, deliberately simple profile, no role measurement/texture.
const profile:BodyProfile={
 torso:[[.8,.12,.07,.08,0],[.9,.115,.07,.075,0],[1.05,.08,.056,.06,0],[1.2,.10,.07,.074,0],[1.35,.05,.035,.04,0]],
 arm:[[0,.035],[.2,.03],[.39,.017],[.43,.012]],
 leg:[[.10,.026,.025,.028,0],[.5,.045,.038,.046,0],[.9,.058,.063,.063,0]],
 chest:[[.035,1.18,.038,.034,.04,.04],[.04,1.22,.03,.034,.035,.035]],chestBlend:[.025,.035],
 spineFurrow:[.002,.0002,1.02,1.08,1.28,1.22],
 rimSearch:[.01,.35],wristExtension:.012,collar:[.02,1.32,-.01],shoulderTip:[-.008,.005,0],
 throat:[0,1.30,0],nape:[0,1.41,0],shoulderRadius:.027,shoulderBlend:.030,armBlend:.012,
 neckRadii:[.032,.029],neckBlend:.027,coreArmBlend:.025,
 spineLevels:[.94,1.04,1.16,1.30,1.40],pitY:[1.27,1.22],pitZ:[.012,-.034],
 clavicleX:[.03,.09],clavicleY:[1.18,1.26],clavicleShare:.68
};
const places:Record<string,number[]>={root:[0,0,0],pelvis:[0,.85,0],spine_01:[0,.94,0],spine_02:[0,1.04,0],spine_03:[0,1.16,0],neck_01:[0,1.30,0],Head:[0,1.40,0],
 clavicle_l:[.024,1.26,0],clavicle_r:[-.024,1.26,0],upperarm_l:[.12,1.26,0],upperarm_r:[-.12,1.26,0],
 lowerarm_l:[.23,1.08,0],lowerarm_r:[-.23,1.08,0],hand_l:[.33,.90,0],hand_r:[-.33,.90,0],
 thigh_l:[.065,.85,0],calf_l:[.062,.47,0],foot_l:[.055,.10,0]};
const joints=Object.entries(places).map(([name,p])=>{const b=new Bone();b.name=name;b.position.fromArray(p);b.updateMatrixWorld(true);return b;});
const bones=new Map(joints.map(b=>[b.name,b]));
const rig:Rig={root:bones.get('root')!,joints,bones,id:new Map(joints.map((b,i)=>[b.name,i])),inverses:joints.map(b=>b.matrixWorld.clone().invert()),segments:[],flat:new Map(),grips:[]};
const original=rig.joints.map(j=>j.matrixWorld.elements.slice());
const body=createBody(profile),wide=createBody({...profile,torso:profile.torso.map(([y,w,f,r,z])=>[y,w*1.20,f,r,z])});
const a=body.rim(Math.PI/2,1.05,0),b=wide.rim(Math.PI/2,1.05,0);
assert(b.x-a.x>.01);assert(Math.abs(b.z-a.z)<1e-9);
const fa=body.figureOf(rig),fb=wide.figureOf(rig);
assert(fa.leg(1,.5,Math.PI/2,.005).distanceTo(fb.leg(1,.5,Math.PI/2,.005))<1e-12);
assert.equal(body.girth(.15),wide.girth(.15));
const cloud=(f:typeof body.trunk)=>carve(f,new Vector3(-.25,.77,-.15),new Vector3(.25,1.39,.18),.012);
const mesh=await cloud(body.trunk),other=await cloud(wide.trunk);
const maxX=(v:number[])=>Math.max(...v.filter((_,i)=>i%3===0));
assert(maxX(other.position)-maxX(mesh.position)>.01);
const sample=wide.flesh(rig,fb),weights:number[]=[],indices:number[]=[],load=new Load();let terms=0;sample(.09,1.05,.02,(id,share)=>{assert(Number.isFinite(share)&&share>=0);load.add(id,share);terms++});load.write(indices,weights);assert(Math.abs(weights.reduce((a,b)=>a+b,0)-1)<1e-10);
assert.deepEqual(original,rig.joints.map(j=>j.matrixWorld.elements.slice()));
console.log('Shared body fixture', {waistRadiusBefore:a.x,waistRadiusAfter:b.x,meshHalfWidthBefore:maxX(mesh.position),meshHalfWidthAfter:maxX(other.position),legUnchanged:true,armUnchanged:true,weightTerms:terms,normalizedWeights:weights});
