import * as T from 'three';
import {Patterns,smooth} from '../../../base/garments/pattern';
import {buildHeadStudy} from './head';
import {buildHair} from './hair';
/** Attach a genuine fixed-topology cranium, optical cavities and separate
 * hair volumes to the same physical rest skeleton as the clothing. */
/** Fresh secondary geometry may contain collapsed loft-tip triangles.
 * Remove their unused vertices before the asset is frozen; never reindex
 * the editable semantic neutral cranium. */
function prepareDetail(g:T.BufferGeometry){
 const p=g.getAttribute('position'),idx=g.index;if(!idx)return g;
 const a=new T.Vector3(),b=new T.Vector3(),c=new T.Vector3(),u=new T.Vector3(),v=new T.Vector3(),keep:number[]=[];
 for(let i=0;i<idx.count;i+=3){
  const x=idx.getX(i),y=idx.getX(i+1),z=idx.getX(i+2);
  a.fromBufferAttribute(p,x);b.fromBufferAttribute(p,y);c.fromBufferAttribute(p,z);
  if(u.subVectors(b,a).cross(v.subVectors(c,a)).lengthSq()>1e-18)keep.push(x,y,z);
 }
 const used=Array.from(new Set(keep)).sort((a,b)=>a-b),map=new Map(used.map((v,i)=>[v,i]));
 if(!used.length)throw Error('Collapsed procedural detail surface');
 const out=new T.BufferGeometry();for(const name of ['position','uv','normal']){
  const attr=g.getAttribute(name);if(!attr)continue;
  const values=used.flatMap(i=>Array.from({length:attr.itemSize},(_,j)=>attr.getComponent(i,j)));
  out.setAttribute(name,new T.Float32BufferAttribute(values,attr.itemSize));
 }
 out.setIndex(keep.map(i=>map.get(i)!));out.computeVertexNormals();out.normalizeNormals();return out;
}
export async function bindHeadStudy(P:Patterns){
 const head=await buildHeadStudy(2,true);head.add(buildHair());head.updateMatrixWorld(true);
 const headID=P.joint('Head'),neckID=P.joint('neck_01');
 head.traverse(o=>{
  if(!(o instanceof T.Mesh))return;
  const source=o.geometry.clone().applyMatrix4(o.matrixWorld);
  const g=o.name==='Explicit low polygon head'?source:prepareDetail(source);
  if(!g.getAttribute('normal'))g.computeVertexNormals();
  const material=o.material as T.MeshStandardMaterial|T.MeshBasicMaterial,color=material.color.getHex();
  const p=g.getAttribute('position'),ids:number[]=[],weights:number[]=[];
  for(let i=0;i<p.count;i++){
   const w=o.name==='Explicit low polygon head'?smooth(1.424,1.466,p.getY(i)):1;
   ids.push(headID,neckID,0,0);weights.push(w,1-w,0,0);
  }
  g.setAttribute('skinIndex',new T.Uint16BufferAttribute(ids,4));g.setAttribute('skinWeight',new T.Float32BufferAttribute(weights,4));
  const m=P.skin(o.name,g,color,!(material instanceof T.MeshBasicMaterial));
  if(material instanceof T.MeshBasicMaterial)m.material=new T.MeshBasicMaterial({color,side:T.DoubleSide});
  m.frustumCulled=false;
 });
}
