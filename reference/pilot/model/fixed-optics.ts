import opticLoops from "../profile/pilot-optic-loops.json";
import {triangleFront} from "../../../base/model/triangle-surface";
import {surfaceStroke} from "../../../base/model/surface-stroke";
import strokes from "../profile/pilot-ink-strokes.json";
import {PILOT_PROJECTION} from "../profile/pilot-projection";
import {makeFixedEyeStudy} from "../../../base/model/fixed-eye";
import {lateralOrbit,orbitalPlane} from "../../../base/model/orbital";
import rim from "../profile/pilot-lid-drawing.json";
import fit from "../profile/pilot-fixed-orbit.json";
import type {Mesh,BufferGeometry} from "three";
import {skull,LIFT} from "./head";
/** Character composition for camera-independent optics. The globe follows the same neutral skin as the
 * socket; it never aims at the viewer or consults a view-key frame. */
export const pilotFaceSkin=(i:number,g:BufferGeometry)=>g.getAttribute('uv').getX(i)<200;
export function pilotFixedEyes(){
 const cache=new Map<string,number>();
 const front=(x:number,y:number)=>{const key=x.toFixed(7)+":"+y.toFixed(7),known=cache.get(key);if(known!==undefined)return known;let lo=.02,hi=.14;for(let k=0;k<19;k++){const mid=(lo+hi)/2;if(skull(x,y,mid)>0)hi=mid;else lo=mid;}const h=(lo+hi)/2;cache.set(key,h);return h;};
 const plane=orbitalPlane({...fit,eyeY:fit.eyeY+LIFT,depthJoin:fit.depthJoin as [number,number]});
 const a=fit.aperture,eye=makeFixedEyeStudy({...a,loops:opticLoops,innerY:a.innerY+LIFT,outerY:a.outerY+LIFT,irisY:a.irisY+LIFT,pigment:fit.pigment,socketSeat:fit.seat,art:{...rim.front,floor:a.floor+LIFT,ceiling:a.ceiling+LIFT}},front,plane);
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
 const {originY,browLift,browWeight,browSpan}=fit.facialInk;
 for(let i=0;i<3;i++){const points=strokes[0].curves[i],mid=(Math.min(...points.map(p=>p[0]))+Math.max(...points.map(p=>p[0])))/2;const coords=points.map(([x,y,r])=>[(i===0?x:mid+(x-mid)*browSpan)*.001,originY+y*.001+(i===0?0:browLift),r*.001*(i===0?1:browWeight)]);
 eye.group.add(surfaceStroke(i===0?'Neutral nose ink':'Neutral brow '+i,coords,surface,i===0?0xba9488:0x39364e,.00030));}
 const m=PILOT_PROJECTION.mouth,h=m.halfWidthMm*.001,base=m.yMm*.001+LIFT,dy=m.curve*m.halfWidthMm**2*.001,th=m.halfStrokeMm*.001;
 eye.group.add(surfaceStroke('Continuous neutral mouth',[[-h,base-dy,.00015],[-h/3,base+dy/3,th*1.25],[h/3,base+dy/3,th*1.25],[h,base-dy,.00015]],surface,0x65483f,.00034));
 return socket;}};
}
