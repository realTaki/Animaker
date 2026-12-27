import * as T from 'three';
import {Springs, type Weather, type Limb, type Swing} from '../../../base/motion/springs';
import {type Rig} from '../pose/rig';
import {willow,MANTLE_RIBS,type WillowProfile} from '../profile/wardrobe';

/** Binds Willow's sewn panels to the original Pilot spring/limb solver. Call
 * once in the bind pose, then pose the anatomical rig before advancing time.
 * The spring solver never asks which camera is looking at the garment. */
export function garmentMotion(root:T.Object3D,rig:Rig,W:WillowProfile=willow){
 const bone=(n:string)=>{const b=rig.bones.get(n);if(!b)throw Error('missing textile joint '+n);return b};
 const limb=(a:string,b:string,r:number,tip:number):Limb=>({a:bone(a),b:bone(b),r,tip});
 const skirts:Swing={...W.fabric.mantle,chains:MANTLE_RIBS.map((_,i)=>'mantle'+i),open:true,
  // Same tapered volume construction as Pilot, scaled to Willow's fitted
  // shorts and soft ankle boots. The tops already lie on the hips.
  clear:.057,radialSlack:.010,inside:['l','r'].flatMap(t=>[
   limb('thigh_'+t,'calf_'+t,.088,.058),limb('calf_'+t,'foot_'+t,.067,.056)
  ])};
 const sleeves:Swing={...W.fabric.sleeve,chains:['l','r'].flatMap(t=>['upperarm','lowerarm'].map(p=>'sleeve_'+p+'_'+t))};
 const chest=bone('spine_03').getWorldPosition(new T.Vector3());
 // Same generic physical solver as the coat. The measured lower rear guides
 // act as one-sided stops; the two visible front locks have shorter travel.
 const hair:Swing[]=(root.userData.hairChains??[]).map((f:{name:string,front:boolean,centers:number[][]})=>({
  chains:[f.name],stiff:f.front?25:14,loose:f.front?18:8.5,damping:.82,air:f.front?.38:1.35,inertia:f.front?.05:.23,weight:2.8,limit:f.front?.035:.17,
  ...(f.front?{radialSlack:.007}:{guide:{depth:f.centers.slice(1).map(p=>p[2]-chest.z+.014)}})
 }));
 const springs=new Springs(root,[skirts,sleeves,...hair],bone('spine_03'));
 return {step(dt:number,time:number,feet:T.Vector3,velocity:T.Vector3,weather:Weather={},gust=0){
   root.updateMatrixWorld(true);springs.update(feet,velocity,gust,time,dt,weather);root.updateMatrixWorld(true);
 }};
}
