import {seatTarsalBrush} from './tarsal-brush';
import form from '../profile/pilot-form.json';
import {applyArtOrbit} from './optical-rest';
import {bindFinalRingWall} from '../../../base/model/ring-bridge';
import {bevelPosteriorAnnulus} from '../../../base/model/optic-loops';
import {wrapFinalCornea} from '../../../base/model/corneal-wrap';
import {irisMeridian} from '../../../base/drawing/iris-paint';
import {anatomicalOpening} from "../../../base/model/anatomical-opening";
import sideSeat from "../profile/pilot-canthus-seat.json";
import {opticSideSeat,cornealChord} from "../../../base/model/optic-loops";
import opticLoops from "../profile/pilot-optic-loops.json";
import {triangleAnchor,triangleFront} from "../../../base/model/triangle-surface";
import {surfaceStroke} from "../../../base/model/surface-stroke";
import strokes from "../profile/pilot-ink-strokes.json";
import {PILOT_PROJECTION} from "../profile/pilot-projection";
import {makeFixedEyeStudy} from "../../../base/model/fixed-eye";
import {lateralOrbit,orbitalPlane} from "../../../base/model/orbital";
import rim from "../profile/pilot-lid-drawing.json";
import fit from "../profile/pilot-fixed-orbit.json";
import {Float32BufferAttribute,type Mesh,type BufferGeometry} from "three";
import {skull,LIFT} from "./head";
/** Character composition for camera-independent optics. The globe follows the same neutral skin as the
 * socket; it never aims at the viewer or consults a view-key frame. */
export const pilotFaceSkin=(i:number,g:BufferGeometry)=>g.getAttribute('uv').getX(i)<200;
export function pilotFixedEyes(){
 const cache=new Map<string,number>();
 const front=(x:number,y:number)=>{const key=x.toFixed(7)+":"+y.toFixed(7),known=cache.get(key);if(known!==undefined)return known;let lo=.02,hi=.14;for(let k=0;k<19;k++){const mid=(lo+hi)/2;if(skull(x,y,mid)>0)hi=mid;else lo=mid;}const h=(lo+hi)/2;cache.set(key,h);return h;};
 const plane=orbitalPlane({...fit,eyeY:fit.eyeY+LIFT,depthJoin:fit.depthJoin as [number,number]});
 const a=fit.aperture,eye=makeFixedEyeStudy({...a,loops:opticLoops,innerY:a.innerY+LIFT,outerY:a.outerY+LIFT,irisY:a.irisY+LIFT,pigment:fit.pigment,irisBrush:fit.irisBrush,socketSeat:fit.seat,art:{...rim.fixed,floor:a.floor+LIFT,ceiling:a.ceiling+LIFT}},front,plane);
 const flare=lateralOrbit({...fit.lateral,eyeY:fit.eyeY+LIFT});
 function roll(g:BufferGeometry,accept?:(i:number,g:BufferGeometry)=>boolean){for(const a of [g.getAttribute('position'),...(g.morphAttributes.position??[])]){
  for(let i=0;i<a.count;i++)if(!accept||accept(i,g))a.setX(i,flare(a.getX(i),a.getY(i),a.getZ(i)));a.needsUpdate=true;}g.computeVertexNormals();g.computeBoundingSphere();}
 let finished=false;
 return {...eye,carve(g:BufferGeometry,accept:(i:number,g:BufferGeometry)=>boolean=pilotFaceSkin){const socket=eye.carve(g,accept);roll(socket,accept);
 if(finished)return socket;finished=true;for(const m of eye.group.children as Mesh[])roll(m.geometry);
 const onMesh=triangleFront(socket,accept),surface=(x:number,y:number)=>{const z=onMesh(x,y);if(z===null)throw Error("Pilot stroke leaves measured skin "+x+","+y);return z;};
 // Place the control net against the *actual indexed face*, not an ideal SDF.
 // Only a forward depth floor is used; X/Y and vertex order are never changed.
 for(const m of eye.group.children as Mesh[])if(m.name==='Sclera and fixed iris'){const pos=m.geometry.getAttribute('position');
  const rim=pos.count-opticLoops.sectors;
  for(let i=0;i<rim;i++){const x=pos.getX(i),y=pos.getY(i),skin=onMesh(x,y);if(skin!==null){
   const fade=Math.max(0,Math.min(1,(rim-i)/opticLoops.sectors)),old=pos.getZ(i);
   pos.setZ(i,old+fade*Math.max(0,skin+opticLoops.profileClearanceMm*.001-old));
  }}
  pos.needsUpdate=true;m.geometry.computeVertexNormals();m.geometry.computeBoundingSphere();}
 const authoredGlobes=new Map<string,BufferGeometry>();for(const m of eye.group.children as Mesh[])if(m.name==='Sclera and fixed iris')authoredGlobes.set(m.userData.side,m.geometry.clone());
 const lateralSeat=opticSideSeat(sideSeat);
 for(const m of eye.group.children as Mesh[]){
  // The upper and lower tarsal margin and lashes already lie on skin. They
  // are not cornea and must not inherit a globe seating correction.
  if(!['Sclera and fixed iris','Globe rear','Scleral rim wall'].includes(m.name))continue;
  const g=m.geometry,p=g.getAttribute('position'),uv=g.getAttribute('uv'),st=sideSeat.opticRest;
  const smooth=(a:number,b:number,x:number)=>{const t=Math.max(0,Math.min(1,(x-a)/(b-a)));return t*t*(3-2*t);};
  // Physical corneal chord in head coordinates: its temporal quadrant has
  // less sagittal fall-off after the globe is seated. The pigment is a single
  // rest map shared by all cameras, including a GLB imported by a game.
  for(let i=0;i<p.count;i++){
   const x=p.getX(i),y=p.getY(i),nx=lateralSeat(x,y),q=uv.getX(i),v=uv.getY(i),B=st.riseBand;
   const band=smooth(B[0],B[1],q)*(1-smooth(B[2],B[3],q)),vertical=1-.75*smooth(.72,1.2,Math.abs(v));
   p.setXYZ(i,nx,y,p.getZ(i)+st.temporalCurvatureRiseMm*.001*band*vertical);
   if(m.name==='Sclera and fixed iris')uv.setX(i,q+st.irisCoordinateTransfer*(Math.abs(nx)-Math.abs(x))/a.irisWidth);
  }
  p.needsUpdate=true;uv.needsUpdate=true;
  g.computeVertexNormals();g.computeBoundingSphere();
  if(m.name==='Sclera and fixed iris'){
   cornealChord(g,opticLoops.rings,opticLoops.sectors,st.chord);
   // Pigment family is independent from the three-dimensional iris seat.
   for(let k=0;k<uv.count;k++){const [u,v]=irisMeridian(uv.getX(k),uv.getY(k),fit.irisMeridian);uv.setXY(k,u,v);}uv.needsUpdate=true;
  }
 }
 // Both disk pigments and cardinal morphology may modify sagittal depth
 // after an eye was made. Reattach the actual wall to the final 3D rings;
 // UV-based re-evaluation can open a physical seam along the temporal canthus.
 for(const side of ['L','R']){
  const parts=(eye.group.children as Mesh[]).filter(m=>m.userData.side===side);
  const front=parts.find(m=>m.name==='Sclera and fixed iris')!.geometry,rear=parts.find(m=>m.name==='Globe rear')!.geometry;
  const ns=opticLoops.sectors,bottom=front.getAttribute('position').count-ns,other=rear.getAttribute('position').count-ns;
  bevelPosteriorAnnulus(front,rear,opticLoops.rings,ns,opticLoops.rearCanthalBevel);
  for(const wall of parts.filter(m=>m.name==='Scleral rim wall')){
   const sign=wall.userData.rimHalf==='upper'?1:-1;
   const ring=Array.from({length:ns/2+1},(_,j)=>(sign*j+ns)%ns);
   bindFinalRingWall(wall.geometry,front,rear,ring.map(j=>bottom+j),ring.map(j=>other+j));
  }
 }
 for(const m of eye.group.children as Mesh[])if(m.name==='Sclera and fixed iris'){const rest=authoredGlobes.get(m.userData.side)!;wrapFinalCornea(rest,m.geometry,(eye.group.children as Mesh[]).filter(o=>o.userData.side===m.userData.side),opticLoops.sectors,{skinClearance:.00045,inkClearance:.00077,extrapolate:.0038,motionEnvelope:fit.lidEnvelope,restInkContact:fit.restInkContact});rest.dispose();}
 const {originY,browLift,browWeight,browSpan,browCurve}=fit.facialInk;
 for(let i=0;i<3;i++){const points=strokes[0].curves[i],mid=(Math.min(...points.map(p=>p[0]))+Math.max(...points.map(p=>p[0])))/2;const coords=points.map(([x,y,r])=>[(i===0?x:mid+(x-mid)*browSpan)*.001,originY+(i===0?y:points[0][1]+(y-points[0][1])*browCurve)*.001+(i===0?0:browLift),r*.001*(i===0?1:browWeight)]);
 const nose=i===0?form.nasalPlane.line.map(([x,y,r])=>[x*.001,y*.001,r*.001]):coords;
 eye.group.add(surfaceStroke(i===0?'Neutral nose ink':'Neutral brow '+i,nose,surface,i===0?0x765244:0x39364e,.00030));}
 const m=PILOT_PROJECTION.mouth,h=m.halfWidthMm*.001,base=m.yMm*.001+LIFT,dy=m.curve*m.halfWidthMm**2*.001,th=m.halfStrokeMm*.001;

 // Locally remove central skin triangles and replace them by a welded
 // multi-ring cavity, behind the already validated physical ocular surfaces.
 // Rest XY comes from the persisted pre-deformation drawing chart; face
 // connectivity, glass and pigments elsewhere are not regenerated.
 let opened=socket;const hole=fit.opening;
 for(const side of [-1,1]){
  const cx=side*a.irisX,cy=a.irisY+LIFT,rx=hole.rimHalfwidthMm*.001,ry=hole.rimHalfheightMm*.001;
  opened=anatomicalOpening(opened,{name:side>0?'Orbit.L':'Orbit.R',layers:hole.layers,
    level:(mesh,i)=>{const uv=mesh.getAttribute('uv'),u=uv.getX(i),v=uv.getY(i);
     if(u>190||v<1300||mesh.getAttribute('position').getZ(i)<.010)return 4;
     return Math.hypot((.001*u-cx)/rx,(.001*v+LIFT-cy)/ry)-1;},
    toward:(p,inset,depth)=>[cx+(p[0]-cx)*(1-inset),cy+(p[1]-cy)*(1-inset),p[2]-depth]});
 }
 // The mouth is a slim *physical* closed slit with concentric outer-lip,
 // vermilion, and inner lining rings; a reference-controlled morph opens its
 // lower half. Both lips share the same original perioral skin, without
 // duplicating left/right mouths or drawing a frontal mouth on each side.
 const lip=fit.mouthTopology,rx=lip.radiusXmm*.001,ry=lip.radiusYmm*.001;
 const cy=(x:number)=>base-dy*Math.min(1,(x/h)**2);
 opened=anatomicalOpening(opened,{name:'Oral.seam',layers:lip.layers,level:(mesh,i)=>{
  const a=mesh.getAttribute('uv'),x=a.getX(i)*.001,y=a.getY(i)*.001+LIFT;
  return Math.abs(x)>.10||mesh.getAttribute('position').getZ(i)<.015?4:Math.hypot(x/rx,(y-cy(x))/ry)-1;
 },toward:(p,inset,d)=>{const x=p[0]*(1-.23*inset),dy=p[1]-cy(p[0]),t=1-Math.min(1,inset/.83);
   // The upper/lower rim approach a narrow, nonzero rest opening while the
   // inner lining and floor turn away from the camera and recede.
   return [x,cy(x)+dy*t+Math.sign(dy)*lip.closedSeamMm*.0005*(1-t),p[2]-d];
 }});
 const all=opened.userData.anatomicalOpenings as {name:string,rings:number[][],floor:number}[],oral=all.find(v=>v.name==='Oral.seam')!;
 const xyz=opened.getAttribute('position'),col=opened.getAttribute('color'),morph=new Float32Array(xyz.array);
 const sourceLoop=oral.rings[0],smooth=(x:number)=>{x=Math.max(0,Math.min(1,x));return x*x*(3-2*x);};
 for(let j=0;j<oral.rings.length;j++)for(let i=0;i<sourceLoop.length;i++){const v=oral.rings[j][i],o=sourceLoop[i],x=xyz.getX(o),y=xyz.getY(o),lower=smooth((cy(x)-y+ry*.08)/(ry*.38));
   const sideTaper=smooth((1-Math.abs(x)/rx)/.30),influence=[0,.18,.70,1.,.91][j];
   morph[v*3+1]-=lip.openingMm*.001*lower*sideTaper*influence;
   if(j>=3){const shade=j===3?.54:1;for(let k=0;k<3;k++)col.setComponent(v,k,col.getComponent(v,k)*(1-shade)+lip.paint[k]*shade);}
 }
 for(let k=0;k<3;k++)col.setComponent(oral.floor,k,lip.paint[k]);morph[oral.floor*3+1]-=lip.openingMm*.00034;
 const key=new Float32BufferAttribute(morph,3);key.name='Lips_part';opened.morphAttributes.position=[key];
 const openG=opened.clone();openG.setAttribute('position',key);openG.computeVertexNormals();opened.morphAttributes.normal=[openG.getAttribute('normal').clone()];openG.dispose();
 // Preserve the skin tangent across the neutral outer vermilion. Recess
 // normals stay physical; a part-open mouth uses the actual deformed normal.
 // Otherwise deep oral walls tilt the shared lower lip normal toward the lamp.
 const normalAt=triangleAnchor(socket,accept),srcN=socket.getAttribute('normal'),dstN=opened.getAttribute('normal');
 for(let j=0;j<3;j++)for(const v of oral.rings[j]){
   const hit=normalAt(xyz.getX(v),xyz.getY(v));if(!hit)continue;const w=[.91,.94,.82][j];
   const ns=[0,1,2].map(k=>srcN.getComponent(hit.ids[0],k)*hit.weights[0]+srcN.getComponent(hit.ids[1],k)*hit.weights[1]+srcN.getComponent(hit.ids[2],k)*hit.weights[2]);
   const out=ns.map((c,k)=>w*c+(1-w)*dstN.getComponent(v,k)),l=Math.hypot(...out);
   if(l>1e-6)dstN.setXYZ(v,out[0]/l,out[1]/l,out[2]/l);
 }dstN.needsUpdate=true;
 const rimHit=triangleFront(opened,accept),lipSeat=(x:number,y:number)=>rimHit(x,y+.00032)??surface(x,y);
 eye.group.add(surfaceStroke('Continuous neutral mouth',[[-h,base-dy,.00013],[-h/3,base+dy/3,th*.95],[h/3,base+dy/3,th*.95],[h,base-dy,.00013]],lipSeat,0x65483f,.00015));
 // One fixed coordinate map registered to the primary front, oblique and
 // profile. Globe, its physical margins, blink samples and skin move together.
 // The same map is evaluated on editable cage points before subdivision.
 applyArtOrbit(opened);for(const m of eye.group.children as Mesh[])applyArtOrbit(m.geometry);
 for(const side of ['L','R'] as const){
   const parts=(eye.group.children as Mesh[]).filter(o=>o.userData.side===side);
   const pen=parts.find(o=>o.name==='Physical tapered upper lash'),cap=parts.find(o=>o.name==='Upper eyelid skin');
   if(!pen||!cap)throw Error('Missing tarsal assembly');
   seatTarsalBrush(pen.geometry,cap.geometry,side);
 }
 return opened;}};
}
