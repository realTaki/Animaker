import * as T from 'three';
import {controlField,type EditableCage} from '../../../base/model/editable-cage';
import form from '../profile/pilot-form.json';
const s=form.oralRest,S=T.MathUtils.smoothstep;
/** A single, camera-independent rest adjustment of the shared perioral cage.
 * Preserve its integrated floor and rings; do not put one mouth on each cheek. */
export function oralRestPoint(p:readonly number[]){
 const [x,y,z]=p,ax=Math.abs(x)*1000,dy=Math.abs(y*1000-s.centerYmm);
 const w=(1-S(ax,...s.outerFalloffXmm as [number,number]))*(1-S(dy,...s.outerFalloffYmm as [number,number]))*S(z*1000,...s.frontBandZmm as [number,number]);
 if(!w)return [x,y,z];
 return [x*(1+w*(s.spanScale-1)),y-.001*w*s.lowerMm,z-.001*w*(s.retractMm+s.cornerSweepMm*S(ax,...s.cornerReachBandMm as [number,number]))];
}

export function fittedOralCage(vertices:number[][],rings:number[][]){
 const out=vertices.map(p=>oralRestPoint(p));
 for(let j=1;j<rings.length;j++)for(const i of rings[j]){
  const p=vertices[i],x=p[0]*1000,center=(s.contactCenterMm-s.cornerFallMm*Math.min(1,(x/s.edgeTransitionMm)**2))*.001;
  out[i][1]+=(center-p[1])*s.restCompression[j];
 }
 return out;
}
/** The line belongs to the real lips. Concentrate ink at each side of
 * the contact and preserve one continuous, opening inner surface. A
 * detached mouth sticker is neither needed nor exported. */
export function paintIntegralLips(g:T.BufferGeometry,cage:EditableCage,level:number){
 const coords=cage.vertices.map(()=>[0]),rings=cage.loops['Oral.seam'];
 for(let j=0;j<rings.length;j++)for(const id of rings[j])coords[id]=[j];
 // Interior floor control points are not boundary-loop IDs.
 const end=rings.length-1,deep=new Set(rings[end]),prior=new Set(rings[end-1]);
 for(const face of cage.faces)if(face.filter(i=>deep.has(i)).length>=2&&!face.some(i=>prior.has(i)))for(const i of face)coords[i]=[end];
 const rows=controlField(cage,level,coords),p=g.getAttribute('position'),c=g.getAttribute('color');
 const skin=new T.Color(s.skinColor),rim=new T.Color(s.upperRimColor),inside=new T.Color(s.innerLipColor),v=new T.Color(),edges=s.inkContourOfRadius;
 const blend=(values:number[],v:number)=>{v=T.MathUtils.clamp(v,0,values.length-1);const lo=Math.floor(v);return T.MathUtils.lerp(values[lo],values[Math.min(values.length-1,lo+1)],v-lo);};
 for(let id=0;id<p.count;id++){const row=rows[id][0];if(row<2.05)continue;
  const t=Math.abs(p.getX(id)*1000)/s.pigmentHalfWidthMm,ink=S(t,edges[0],edges[1])*(1-.55*S(t,edges[2],edges[3]));
  v.copy(skin).lerp(inside,blend(s.rowInside,row)).lerp(rim,ink*blend(s.rowPaint,row));
  c.setXYZ(id,v.r,v.g,v.b);
 }c.needsUpdate=true;
}
export function removeWitnessInk(root:T.Object3D){
 let old:T.Object3D|undefined;root.traverse(o=>{if(o.name.replace(/_/g,' ')==='Continuous neutral mouth')old=o});
 if(!old)throw Error('Missing obsolete physical mouth witness');old.removeFromParent();
}
