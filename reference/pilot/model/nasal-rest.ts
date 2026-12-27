import * as T from 'three';
import cfg from '../profile/pilot-nasal-rest.json';
import {triangleAnchor,triangleFront} from '../../../base/model/triangle-surface';
const offsets=new Map<number,number[]>(cfg.offsetsMm.map(([id,y,z])=>[id,[0,y*.001,z*.001]]));
export const nasalOffset=(id:number)=>offsets.get(id)??[0,0,0];
export const nasalRestPoint=(p:readonly number[],id:number)=>{const d=nasalOffset(id);return [p[0],p[1]+d[1],p[2]+d[2]];};
const mounts=new WeakMap<T.BufferGeometry,{before:number[][];change:number[][]}>();
export function markNasalRest(g:T.BufferGeometry,after:number[][],change:number[][]){
 const before=after.map((p,i)=>p.map((v,k)=>v-change[i][k]));mounts.set(g,{before,change});return before;
}
/** Carry the existing narrow ink ribbon on the final editable nose. Re-seat
 * on real triangles, and keep its original genuinely shallow ink relief. */
export function reseatNasalInk(root:T.Object3D,g:T.BufferGeometry){
 const binding=mounts.get(g);if(!binding)return;
 const items:T.Mesh[]=[];root.traverse(o=>{if(o instanceof T.Mesh&&/^Neutral[ _]nose[ _]ink$/.test(o.name))items.push(o);});
 if(items.length!==1)throw Error('Missing unique Pilot nose line in fixed head');
 const original=new T.BufferGeometry().setAttribute('position',new T.Float32BufferAttribute(binding.before.flat(),3));original.setIndex(g.index);
 const local=(i:number,q:T.BufferGeometry)=>{const p=q.getAttribute('position');return Math.abs(p.getX(i))<.028&&p.getY(i)>1.474&&p.getY(i)<1.522&&p.getZ(i)>.063;};
 const locate=triangleAnchor(original,local),front=triangleFront(g,local);const mesh=items[0],p=mesh.geometry.getAttribute('position') as T.BufferAttribute;
 for(let i=0;i<p.count;i++){const x=p.getX(i),y=p.getY(i),a=locate(x,y);if(!a)throw Error('Nose ink is outside its source surface');
  const dy=a.ids.reduce((v,j,k)=>v+binding.change[j][1]*a.weights[k],0),h=front(x,y+dy);
  if(h===null)throw Error('Nose ink is outside its finished surface');
  const lift=i%3===1?.000345:.00030;p.setXYZ(i,x,y+dy,h+lift);
 }p.needsUpdate=true;mesh.geometry.computeVertexNormals();mesh.geometry.computeBoundingSphere();original.dispose();
}
