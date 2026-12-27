import * as T from 'three';
import {surface} from '../../../base/neutral-study/surfaces.mjs';
import {tracedLock} from '../../../base/neutral-study/traced-lock.mjs';
import {shell,table} from '../../../base/model/form';
import {fringe,longLocks} from '../profile/hair';
const fill=(color:number)=>new T.MeshStandardMaterial({color,roughness:1,side:T.DoubleSide});
/** The physical crown and coiffure are independent of the skin cage and
 * camera. All leaf guides in character profile are ordinary 3D landmarks. */
export function buildHair(){
 const h=new T.Group();h.name='Willow hair';
 const crown=surface('Cream crown',80,28,(u,v)=>{
  const angle=2*Math.PI*u,c=Math.cos(angle),end=1.58+.40*(1-c)/2-.36*Math.max(c,0);
  const a=.005+(end-.005)*v,flute=.0025*Math.cos(8*angle+.25*Math.cos(a*2))*Math.sin(a);
  return [(.117+flute)*Math.sin(a)*Math.sin(angle),1.608+(.127+.001*Math.cos(3*angle))*Math.cos(a),-.006+(.135+flute)*Math.sin(a)*Math.cos(angle)];
 },fill(0xf3e5c4));h.add(crown);
 const inner=shell(72,32,(u,v)=>{
  const a=1.14+(2*Math.PI-2.28)*u, side=Math.abs(Math.sin(a)), back=(1-Math.cos(a))/2;
  const x=table([[0,.16],[.24,.168],[.52,.143],[.76,.126],[1,.083]],v,1);
  const z=table([[0,.155],[.24,.152],[.52,.124],[.76,.126],[1,.100]],v,1);
  const flutter=.013*Math.sin(v*6+2*a)*Math.sin(Math.PI*v);
  const y=1.127+.038*Math.cos(4*a+.4)*(1-v)*(1-v)+.523*v-.025*Math.sin(Math.PI*v)*side;
  return new T.Vector3((x+flutter)*Math.sin(a),y,-.006+(z+flutter)*Math.cos(a));
 },.016,false);
 const gi=new T.BufferGeometry();gi.setAttribute('position',new T.Float32BufferAttribute(inner.position,3));gi.setAttribute('normal',new T.Float32BufferAttribute(inner.normal,3));gi.setAttribute('uv',new T.Float32BufferAttribute(inner.uv,2));gi.setIndex(inner.index);const innerMesh=new T.Mesh(gi,fill(0xefdcba));innerMesh.name='Inner scalp curtain';h.add(innerMesh);
 const ink=new T.MeshBasicMaterial({color:0x9a8466,side:T.DoubleSide});
 for(const k of [...longLocks,...fringe])h.add(tracedLock(k.name,k.rails,k.normal,fill(k.color),{depth:k.depth,ink,edge:k.edge}));
 return h;
}
