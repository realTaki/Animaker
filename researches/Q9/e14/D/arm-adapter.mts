import fs from "node:fs";
import {Vector3} from "three";
import {createBody} from "./base/model/body.ts";
import {bodyProfile} from "./tasks/pilot/profile/body.ts";
const data=JSON.parse(fs.readFileSync("field-observations.json","utf8"));
const orig=new Vector3(...data.origin), shoulder=new Vector3(...data.joints.UpperArm_L), elbow=new Vector3(...data.joints.LowerArm_L), wrist=new Vector3(...data.joints.Hand_L);
const end=wrist.clone().addScaledVector(wrist.clone().sub(elbow).normalize(),bodyProfile.wristExtension),UP=shoulder.distanceTo(elbow),LOW=elbow.distanceTo(end),full=UP+LOW;
const map:any={upperarm_l:"UpperArm_L",lowerarm_l:"LowerArm_L",hand_l:"Hand_L",thigh_l:"UpperLeg_L",calf_l:"LowerLeg_L",foot_l:"Foot_L"};let bones=new Map();
for(const [k,v] of Object.entries(map)){let q=data.joints[v as string];bones.set(k,{getWorldPosition:(x:Vector3)=>x.set(...q)});}
const rig:any={bones};
const prior=bodyProfile.arm.map(q=>[q[0]/bodyProfile.arm.at(-1)![0]*full,q[1]]);
function interp(x:number,rows:number[][]){if(x<=rows[0][0])return rows[0][1];for(let i=1;i<rows.length;i++)if(x<=rows[i][0]){let a=rows[i-1],b=rows[i],s=(x-a[0])/(b[0]-a[0]);return a[1]*(1-s)+b[1]*s}return rows.at(-1)![1]}
function position(localX:number){let x=orig.x+localX,a=x<=elbow.x?shoulder:elbow,b=x<=elbow.x?elbow:end;let t=(x-a.x)/(b.x-a.x),p=a.clone().lerp(b,t);return {p,down:(x<=elbow.x?0:UP)+a.distanceTo(b)*t}}
const meas=data.samples.map((x:any)=>[position(x.x).down,x.radius]);let ratio=meas.map((q:number[])=>q[1]/interp(q[0],prior)).sort((a:number,b:number)=>a-b),scale=ratio[Math.floor(ratio.length/2)];
let proposal:any=[];let specs=[[0,0]];for(let a of [.25,.5,.75,1])for(let o of [-.002,0,.002])specs.push([a,o]);
let start=performance.now();
for(let i=0;i<specs.length;i++){
 if(performance.now()-start>=60000)break;
 let [alpha,offset]=specs[i],profile=JSON.parse(JSON.stringify(bodyProfile));let rows=prior.filter(q=>q[0]<meas[0][0]||q[0]>meas.at(-1)[0]).map(q=>[q[0],q[1]*scale]);rows.push(...meas.map((q:number[])=>[q[0],Math.max(.003,(1-alpha)*interp(q[0],prior)*scale+alpha*q[1]+offset)]));rows.sort((a:number[],b:number[])=>a[0]-b[0]);profile.arm=rows;
 let fig=createBody(profile).figureOf(rig);let points:any=[];let bad=0;let begin=performance.now();
 for(let x of data.final_x){let {p}=position(x),ring:any=[];for(let j=0;j<16;j++){
  let phi=j*2*Math.PI/16,y=Math.cos(phi),z=Math.sin(phi);let f=(r:number)=>fig.arm(p.x,p.y+y*r,p.z+z*r).gap;
  if(!(f(0)<0&&f(.07)>0)){bad++;continue}
  let lo=0,hi=.07;for(let k=0;k<24;k++){let m=(lo+hi)/2;if(f(m)<0)lo=m;else hi=m}
  ring.push([p.x-orig.x,p.y+y*(lo+hi)/2-orig.y,p.z+z*(lo+hi)/2-orig.z]);
 }points.push(ring)}
 proposal.push({index:i,alpha,offset,profile_arm:rows,points,failed_brackets:bad,field_ms:performance.now()-begin});
}
fs.writeFileSync("field-candidates.json",JSON.stringify({source_prior_profile_arm:bodyProfile.arm,original_armBlend:bodyProfile.armBlend,original_wristExtension:bodyProfile.wristExtension,mapped_native_UP:UP,mapped_native_LOW:LOW,observed_scalar_girth_samples:meas,prior_scale:scale,proposals:proposal,seconds:(performance.now()-start)/1000}));
