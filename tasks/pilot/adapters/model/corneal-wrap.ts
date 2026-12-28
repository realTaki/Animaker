import {BufferGeometry,Mesh} from 'three';
import {guardMorphEnvelope,type MorphEnvelope} from './morph-envelope';
import {seatProjectedMotion,seatProjectedPatch} from './projected-clearance';
import {triangleAnchor} from './triangle-surface';

/** Transport tarsal skin/ink in the eye's authored rest chart onto the *final*
 * seated cornea. When a sculpt modifies a globe after the blink was made,
 * old lids can cut the temporal sclera even with correctly named glTF targets.
 * This operation edits the real morph positions offline, not their draw order.
 * Two positive-length clearance values are in local scene units. */
export function wrapFinalCornea(authored:BufferGeometry,finished:BufferGeometry,parts:Mesh[],sectors:number,
  cfg:{skinClearance:number;inkClearance:number;extrapolate:number;motionEnvelope?:MorphEnvelope;restInkContact?:{clearance:number;maximumLift:number;substeps?:number}}){
 const rest=authored.getAttribute('position'),surf=finished.getAttribute('position'),norm=finished.getAttribute('normal');
 if(!rest||!surf||!norm||rest.count!==surf.count||sectors<8||rest.count<sectors+1||Math.min(cfg.skinClearance,cfg.inkClearance,cfg.extrapolate)<=0)
  throw Error('Incompatible corneal rest/surface charts');
 const map=triangleAnchor(authored),n=rest.count,cl=(t:number)=>Math.max(0,Math.min(1,t));
 function closest(x:number,y:number){
  const h=map(x,y);if(h)return {ids:h.ids,weights:h.weights,fade:1,dist:0};
  let best=Infinity,jj=0,frac=0;
  for(let j=0;j<sectors;j++){const a=n-sectors+j,b=n-sectors+(j+1)%sectors,rx=rest.getX(a),ry=rest.getY(a),dx=rest.getX(b)-rx,dy=rest.getY(b)-ry,t=cl(((x-rx)*dx+(y-ry)*dy)/(dx*dx+dy*dy||1)),e=(x-rx-t*dx)**2+(y-ry-t*dy)**2;
   if(e<best){best=e;jj=j;frac=t;}}
  const d=Math.sqrt(best),f=cl(1-d/cfg.extrapolate);return {ids:[n-sectors+jj,n-sectors+(jj+1)%sectors],weights:[1-frac,frac],fade:f*f*(3-2*f),dist:d};
 }
 for(const mesh of parts){const role=mesh.userData.role,skin=role==='Upper eyelid skin'||role==='Lower eyelid skin',
  ink=role==='Physical tapered upper lash'||role==='Lower waterline'||role==='Tapered lower lash';if(!skin&&!ink)continue;
  const g=mesh.geometry,restPos=g.getAttribute('position'),keys=g.morphAttributes.position??[];
  // The zero-weight upper skin may itself cover part of the cornea.
  // Seat it too: leaving only that pose in the old chart makes early blink
  // interpolation run through the globe. Preserve absolute key semantics.
  if(g.morphTargetsRelative)throw Error('Expected absolute authored lid keys');
  // Stationary calligraphic ink is an authored rest line. Do not pull it
  // onto the white cornea when the eye is open; transported target lines
  // still follow the cover as the lids close.
  for(const v of (skin?[restPos,...keys]:keys)){
   for(let i=0;i<v.count;i++){
    const x=v.getX(i),y=v.getY(i),z=v.getZ(i),h=closest(x,y);if(!h.fade)continue;
    const dot=(a:typeof surf,k:number)=>h.ids.reduce((s,id,j)=>s+h.weights[j]*a.getComponent(id,k),0);
    const deltaX=dot(surf,0)-dot(rest,0),deltaY=dot(surf,1)-dot(rest,1);
    let nx=dot(norm,0),ny=dot(norm,1),nz=dot(norm,2),len=Math.hypot(nx,ny,nz)||1;
    nx/=len;ny/=len;nz/=len;if(nz<0){nx=-nx;ny=-ny;nz=-nz;}
    const gap=skin?cfg.skinClearance:cfg.inkClearance;
    const w=h.fade; const tx=x+deltaX+nx*gap,ty=y+deltaY+ny*gap,tz=dot(surf,2)+nz*gap;
    // Outside the corneal perimeter retain the original skin transition.
    // Raised ink beyond the opening remains seated on the true outer skin.
    v.setXYZ(i,x+(tx-x)*w,y+(ty-y)*w,z+((h.dist>0?Math.max(z,tz):tz)-z)*w);
   }
   v.needsUpdate=true;
  }
  if(skin&&cfg.motionEnvelope)mesh.userData.morphClearance=guardMorphEnvelope(g,finished,cfg.motionEnvelope);
  g.computeBoundingSphere();
 }

 // The lashes are authored on a drawing surface. If the final settled
 // upper lid actually passes through an open pen, move only the overlapping
 // portion outward. Never project the entire pen onto the eyeball.
 if(cfg.restInkContact){
  const upper=parts.find(m=>m.userData.role==='Upper eyelid skin'),pen=parts.find(m=>m.userData.role==='Physical tapered upper lash');
  if(!upper||!pen)throw Error('Missing upper-lid resting contact pair');
  const contact=cfg.restInkContact;
  pen.userData.lidInkContact=contact.substeps===undefined?seatProjectedPatch(pen.geometry,upper.geometry,contact):seatProjectedMotion(pen.geometry,upper.geometry,{...contact,substeps:contact.substeps});
 }
}
