import * as T from 'three';
import {Patterns,smooth} from '../../../base/garments/pattern';
import {neutralHead} from './head';
import {buildAuthoredHead} from './authored-head';
import {type Chain} from '../pose/rig';
import {buildHair} from './hair';
import {willowHeadProportion} from '../profile/proportions';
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
 const out=new T.BufferGeometry();for(const name of ['position','uv','normal','color']){
  const attr=g.getAttribute(name);if(!attr)continue;
  const values=used.flatMap(i=>Array.from({length:attr.itemSize},(_,j)=>attr.getComponent(i,j)));
  out.setAttribute(name,new T.Float32BufferAttribute(values,attr.itemSize));
 }
 out.setIndex(keep.map(i=>map.get(i)!));
 // The actual morph endpoints must retain exactly the same vertex remap.
 out.morphTargetsRelative=g.morphTargetsRelative;
 if(g.morphAttributes.position)out.morphAttributes.position=g.morphAttributes.position.map(attr=>{
  const a=new T.Float32BufferAttribute(used.flatMap(i=>[attr.getX(i),attr.getY(i),attr.getZ(i)]),3);a.name=attr.name;return a;
 });
 out.computeVertexNormals();out.normalizeNormals();return out;
}
function physicalHeadPoint(p:T.Vector3,headScale:number,isCranium:boolean,isHair:boolean){
 const restY=p.y,pivot=willowHeadProportion.neckPivotY;
 const rooting=isCranium?smooth(1.424,1.472,restY):isHair?(.40+.60*smooth(1.10,1.470,restY)):1;
 const xz=1+(headScale-1)*rooting,yGain=isHair?(1+(headScale-1)*(willowHeadProportion.freeHairGain+(1-willowHeadProportion.freeHairGain)*smooth(1.10,1.470,restY))):xz;
 return p.set(p.x*xz,pivot+(restY-pivot)*yGain,p.z*xz);
}
const hairStations=[.27,.44,.63,.82,1];
export type HairChain={chain:Chain;label:string;front:boolean;stations:number[];restCenters:T.Vector3[]};
/** Derive armature centers from the actual real closed-ribbon rings rather than
 * a different approximation of the authored curve. The upper comb stays on Head. */
export async function createHeadAssembly(headScale=willowHeadProportion.headScale){
 const head=buildAuthoredHead();head.add(buildHair(neutralHead(2)));head.updateMatrixWorld(true);
 const facts:HairChain[]=[];
 head.traverse(o=>{
  if(!(o instanceof T.Mesh)||!(/^(Long side curl|Back curling curtain|Front cheek lock|Front drape lock|Inner layered lock).* solid$/.test(o.name)))return;
  const p=o.geometry.attributes.position,uv=o.geometry.attributes.uv,centers=hairStations.map(t=>{
   const best=Math.round(t*56)/56,a=new T.Vector3();let n=0;
   for(let i=0;i<p.count;i++)if(Math.abs(uv.getY(i)-best)<1e-5){a.add(new T.Vector3().fromBufferAttribute(p,i));n++}if(!n)throw Error('Missing true ribbon ring '+o.name);return physicalHeadPoint(a.multiplyScalar(1/n),headScale,false,true);
  });
  const name='hairstrand'+facts.length,label=o.name.replace(/ solid$/,'');facts.push({chain:{name,parent:'Head',points:centers},label,front:/^Front (cheek|drape) lock/.test(label),stations:hairStations,restCenters:centers});
 });
 return {head,facts,headScale};
}
export async function bindHeadStudy(P:Patterns,headScale=willowHeadProportion.headScale,assembly?:Awaited<ReturnType<typeof createHeadAssembly>>){
 const {head,facts}=assembly??await createHeadAssembly(headScale);
 const headID=P.joint('Head'),neckID=P.joint('neck_01');
 head.traverse(o=>{
  if(!(o instanceof T.Mesh))return;
  const source=o.geometry.clone().applyMatrix4(o.matrixWorld);
  const g=o.name==='Explicit low polygon head'?source:prepareDetail(source);
  if(!g.getAttribute('normal'))g.computeVertexNormals();
  const material=o.material as T.MeshStandardMaterial|T.MeshBasicMaterial,color=material.color.getHex();
  const isCranium=o.name==='Explicit low polygon head'||o.name==='Fixed mandibular ink',isHair=/crown|curtain|curl|lock|fringe|temple rim|cowlick/i.test(o.name);
  const p=g.getAttribute('position'),ids:number[]=[],weights:number[]=[],uv=g.getAttribute('uv');
  const strand=facts.find(k=>o.name===k.label+' solid'||o.name===k.label+' parting ink'||o.name===k.label+' strand ink');
  for(let i=0;i<p.count;i++){
   const restY=p.getY(i),w=isCranium?smooth(1.424,1.466,restY):1;
   if(strand&&assembly){
    const time=uv?uv.getY(i):((Math.floor(i/2)+1)/56),stations=strand.stations;
    let k=0;while(k<stations.length-2&&time>stations[k+1])k++;
    const blend=smooth(stations[k],stations[k+1],time),free=smooth(.20,.42,time);
    ids.push(headID,P.joint(strand.chain.name+'_'+k),P.joint(strand.chain.name+'_'+(k+1)),0);weights.push(1-free,free*(1-blend),free*blend,0);
   }else{ids.push(headID,neckID,0,0);weights.push(w,1-w,0,0);}
   // Role-wide physical size adjustment, pin the base of the neck and retain
   // the cranium's pre-edit attachment weights exactly.
   const q=physicalHeadPoint(new T.Vector3().fromBufferAttribute(p,i),headScale,isCranium,isHair);
   p.setXYZ(i,q.x,q.y,q.z);
  }
  p.needsUpdate=true;g.computeVertexNormals();g.normalizeNormals();
  if(g.morphAttributes.position?.length){
   if(g.morphTargetsRelative)throw Error('Physical head assembly expects absolute endpoint cages');
   g.morphAttributes.normal=g.morphAttributes.position.map(attr=>{
    for(let i=0;i<attr.count;i++){const q=physicalHeadPoint(new T.Vector3().fromBufferAttribute(attr,i),headScale,isCranium,isHair);attr.setXYZ(i,q.x,q.y,q.z);}
    const end=new T.BufferGeometry();end.setAttribute('position',attr);end.setIndex(g.index);end.computeVertexNormals();end.normalizeNormals();
    const normal=end.getAttribute('normal') as T.BufferAttribute;normal.name=attr.name;end.dispose();return normal;
   });
  }
  g.computeBoundingSphere();
  g.setAttribute('skinIndex',new T.Uint16BufferAttribute(ids,4));g.setAttribute('skinWeight',new T.Float32BufferAttribute(weights,4));
  // P.skin strips the generic packed glove-color channel. Explicit authored
  // portable facial pigment is an actual, separately opted-in vertex COLOR_0.
  const pigment=material.vertexColors&&(material instanceof T.MeshBasicMaterial||o.name==='Explicit low polygon head')?g.getAttribute('color'):undefined;
  const m=P.skin(o.name,g,color,!(material instanceof T.MeshBasicMaterial));
  if(pigment){g.setAttribute('color',pigment);(m.material as T.MeshStandardMaterial).vertexColors=true;}
  if(material instanceof T.MeshBasicMaterial)m.material=new T.MeshBasicMaterial({color,side:T.DoubleSide,vertexColors:!!pigment});
  m.frustumCulled=false;
 });
}
