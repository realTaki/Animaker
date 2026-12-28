import * as T from 'three';
import profile from '../profile/calm-gaze.json';
export const CALM_GAZE='CalmGaze';
/** This is a role-specific physical expression endpoint. It starts from
 * an already verified intermediate eyelid shape and uses one continuous,
 * localized coordinate map for every actual optical part and the skin.
 * The old open/joy/blink shapes are not replaced or camera-dependent. */
const P=profile.parameters;
const smooth=(v:number,a:number,b:number)=>T.MathUtils.smoothstep(v,a,b);
const eyePart=(n:string)=>/^(Explicit low polygon head|White of eye |Iris (dark limbus|blue) |Pupil |Lower iris blush |Upper specular light |Physical eyelid ink |Upper lid fold |Warm eyebrow )/.test(n);
const V=new T.Vector3(),B=new T.Vector3();
/** Actual anatomical lid interpolation: a role may keep the lower lid
 * more open while moving the upper lid along the already authored blink.
 * Weight depends on the fixed neutral local eye neighborhood, not yaw. */
export function calmBlinkWeight(y:number,params=P){
 const q=params as typeof P&{baseBlinkLower?:number,baseBlinkUpper?:number,blinkBlendHalfWidth?:number};
 if(q.baseBlinkLower===undefined||q.baseBlinkUpper===undefined)return q.baseBlink;
 const half=q.blinkBlendHalfWidth??.012;
 return T.MathUtils.lerp(q.baseBlinkLower,q.baseBlinkUpper,smooth(y,q.centerY-half,q.centerY+half));
}
export function calmTransform(q:T.Vector3,params=P){
 const P=params;
 const side=Math.sign(q.x),x=Math.abs(q.x),dx=x-P.centerX;
 const wx=1-smooth(Math.abs(dx),P.plateauX,P.falloffX),wy=smooth(q.y,P.lowerY,P.lowerPlateau)*(1-smooth(q.y,P.upperPlateau,P.upperY));
 // The center's upper arch falls more than the tapered endpoints. This
 // produces the flatter eyelid seen in the calm source frames; map is
 // smoothly zero away from the actual eye neighborhood.
 const u=T.MathUtils.clamp(dx/P.plateauX,-1,1),upper=smooth(q.y,P.centerY,P.centerY+.016);
 q.x=side*(x-P.horizontalShrink*dx*wx*wy);
 q.y-=wx*wy*upper*(P.upperFlatten*(1-.55*u*u)+P.outerSlope*u);
 return q;
}
export function attachCalmGaze(root:T.Object3D){
 root.traverse(o=>{
  if(!(o instanceof T.Mesh)||!eyePart(o.name))return;
  const g=o.geometry,p=g.getAttribute('position');const morphs=g.morphAttributes.position??[],blink=morphs.find(v=>v.name==='Blink');
  if(g.morphTargetsRelative&&morphs.length)throw Error('Role calm endpoint expects physical absolute targets');
  if(!p||!g.index)throw Error('Missing actual eye geometry');
  const data:number[]=[];
  for(let i=0;i<p.count;i++){
   V.fromBufferAttribute(p,i);
   if(blink)V.lerp(B.fromBufferAttribute(blink,i),calmBlinkWeight(V.y));
   data.push(...calmTransform(V).toArray());
  }
  const endpoint=new T.Float32BufferAttribute(data,3);endpoint.name=CALM_GAZE;
  const shape=new T.BufferGeometry();shape.setAttribute('position',endpoint);shape.setIndex(g.index);shape.computeVertexNormals();shape.normalizeNormals();const normal=shape.getAttribute('normal').clone();normal.name=CALM_GAZE;shape.dispose();
  // Complete absolute positions AND normals for existing shape slots.
  // Old named endpoint values remain byte-for-byte geometrically identical.
  const normalTargets=g.morphAttributes.normal??[];
  if(normalTargets.length!==morphs.length)throw Error('Existing shape normal correspondence missing');
  g.morphTargetsRelative=false;(g.morphAttributes.position??=[]).push(endpoint);(g.morphAttributes.normal??=[]).push(normal);
  o.updateMorphTargets();
 });
}
export function setWillowCalm(root:T.Object3D,value:number){
 root.traverse(o=>{if(o instanceof T.Mesh&&o.morphTargetDictionary&&CALM_GAZE in o.morphTargetDictionary)o.morphTargetInfluences![o.morphTargetDictionary[CALM_GAZE]]=T.MathUtils.clamp(value,0,1)});
}
