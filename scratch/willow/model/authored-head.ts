/** Authority for the accepted role craniofacial assembly. The numeric
 * identity is independent of camera and does not call the old procedural
 * face generator. All arrays are cloned before role skin/rig transforms. */
import * as T from 'three';
import asset from '../profile/head-authoring-r46b.json';
import {unpackArray,applySparseDelta,validateAssetTopology} from '../../../base/neutral-study/editable-asset.mjs';
import {bindCageEditIdentity} from '../../../base/neutral-study/cage-edit-propagation.mjs';
const controls=['neutral','Joy','Blink','ClosedSmile','CalmGaze','GazeUp'];
const copy=<A>(a:A):A=>JSON.parse(JSON.stringify(a));
const triples=(a:Float32Array|Float64Array)=>Array.from({length:a.length/3},(_,i)=>[a[3*i],a[3*i+1],a[3*i+2]]);
const finite=(v:any,n:number)=>Array.isArray(v)&&v.length===n&&v.every(Number.isFinite);
type Attr={itemSize:number;normalized:boolean;base:Float32Array};
type DPart={record:(typeof asset.parts)[number];attributes:Record<string,Attr>;indices:Uint16Array|Uint32Array};
let cached:Map<string,DPart>|undefined;
function authored(){
 if(cached)return cached;
 if(asset.schema!=='animaker-editable-role-head-v1'||asset.origin.units!=='m'||asset.profile.subdivisionDepth!==2||!asset.profile.withOptics||!asset.profile.absoluteMorphTargets||JSON.stringify(Object.keys(asset.controls))!==JSON.stringify(controls))throw Error('Invalid accepted Willow authoring profile');
 validateAssetTopology(asset.low);
 const map=new Map<string,DPart>();
 for(const p of asset.parts){
  if(map.has(p.id)||!p.id||!p.name||p.morphTargetsRelative!==false)throw Error('Invalid stable authored part identity');
  const a=Object.fromEntries(Object.entries(p.attributes).map(([k,r])=>[k,{itemSize:r.itemSize,normalized:r.normalized,base:unpackArray(r.values)}])) as Record<string,Attr>,i=unpackArray(p.indices),n=a.position?.base.length/3;
  if(!(a.position?.base instanceof Float32Array)||a.position.itemSize!==3||!Number.isInteger(n)||n<3||!(i instanceof Uint16Array||i instanceof Uint32Array)||!i.length||i.length%3||i.some(x=>x>=n))throw Error('Invalid actual authored index or positions: '+p.name);
  for(const [k,v]of Object.entries(a))if(!(v.base instanceof Float32Array)||v.normalized||!Number.isInteger(v.itemSize)||v.itemSize<1||v.itemSize>4||v.base.length!==n*v.itemSize||!['position','normal','uv','color'].includes(k))throw Error('Invalid actual authored role attribute '+k);
  const order=p.morphOrder as Record<string,string[]>,ep=p.endpoints as Record<string,{attributes:Record<string,unknown>}>;
  for(const [k,list]of Object.entries(order)){
   if(!a[k]||!Array.isArray(list)||new Set(list).size!==list.length||list.some(x=>!controls.includes(x)||x==='neutral'||!ep[x]?.attributes[k]))throw Error('Invalid actual authored morph order '+p.name+' '+k);
   for(const name of list)applySparseDelta(a[k].base,ep[name].attributes[k]);
  }
  for(const [name,x]of Object.entries(ep))if(!Object.entries(x.attributes).every(([k])=>order[k]?.includes(name)))throw Error('Unconsumed actual endpoint '+name);
  if(!finite(p.transform.position,3)||!finite(p.transform.quaternion,4)||!finite(p.transform.scale,3)||typeof p.transform.visible!=='boolean')throw Error('Invalid authored transform');
  if(!['basic','standard'].includes(p.material.kind)||!finite(p.material.color,3))throw Error('Invalid actual authored material');
  map.set(p.id,{record:p,attributes:a,indices:i});
 }
 const h=map.get(asset.high.positionPartId);if(!h||h.record.name!=='Explicit low polygon head')throw Error('Missing authoritative authored high position part');
 const high={vertices:triples(h.attributes.position.base),faces:asset.high.faces,labels:asset.high.labels};validateAssetTopology(high);
 const identity=bindCageEditIdentity({low:asset.low,levels:2,sourceId:asset.origin.sourceCommit+':'+asset.origin.sourceAssetSHA256});
 if(identity.highFaces.length!==high.faces.length||identity.highFaces.some((f,i)=>f.length!==high.faces[i].length||f.some((n,k)=>n!==high.faces[i][k])))throw Error('Actual low/high polygon correspondence changed');
 if(identity.highLabels.length!==high.labels.length||identity.highLabels.some((s,i)=>s!==high.labels[i]))throw Error('Actual low/high stable vertex lineage changed');
 const flat=high.faces.flatMap(f=>f.slice(1,-1).flatMap((_,i)=>[f[0],f[i+1],f[i+2]]));
 if(flat.length!==h.indices.length||flat.some((v,i)=>v!==h.indices[i]))throw Error('Actual high triangle correspondence changed');
 const partOrder=asset.order.map(x=>x.part);
 if(partOrder.length!==map.size||new Set(partOrder).size!==map.size||partOrder.some(x=>!map.has(x)))throw Error('Unconsumed stable ordered authored part');
 const lowBase=Float64Array.from(asset.low.vertices.flat());for(const r of Object.values(asset.lowEndpoints))applySparseDelta(lowBase,r);
 cached=map;return map;
}
function meshPart(p:DPart){
 const g=new T.BufferGeometry(),r=p.record;
 for(const [k,a]of Object.entries(p.attributes))g.setAttribute(k,new T.BufferAttribute(a.base.slice(),a.itemSize,a.normalized));
 g.setIndex(new T.BufferAttribute(p.indices.slice(),1));
 for(const group of r.groups)g.addGroup(group.start,group.count,group.materialIndex);
 g.setDrawRange(r.drawRange.start,r.drawRange.count??Infinity);
 g.morphTargetsRelative=false;const ep=r.endpoints as Record<string,{attributes:Record<string,unknown>}>;
 for(const [k,list]of Object.entries(r.morphOrder as Record<string,string[]>)){
  g.morphAttributes[k]=list.map(name=>{const a=new T.Float32BufferAttribute(applySparseDelta(p.attributes[k].base,ep[name].attributes[k]),p.attributes[k].itemSize,p.attributes[k].normalized);a.name=name;return a;});
 }
 const m=r.material,common={color:new T.Color().fromArray(m.color),side:m.side as T.Side,vertexColors:m.vertexColors,opacity:m.opacity,transparent:m.transparent,depthWrite:m.depthWrite,depthTest:m.depthTest,alphaTest:m.alphaTest,visible:m.visible,name:m.name,userData:copy(m.userData)};
 const material=m.kind==='basic'?new T.MeshBasicMaterial(common):new T.MeshStandardMaterial({...common,metalness:m.metalness,roughness:m.roughness});
 const o=new T.Mesh(g,material),t=r.transform;o.name=r.name;o.userData=copy(r.userData);o.position.fromArray(t.position);o.quaternion.fromArray(t.quaternion);o.scale.fromArray(t.scale);o.visible=t.visible;
 return o;
}
/** Current role has one authored production identity; not a generator
 * fallback. Morphs remain the existing ordinary absolute endpoint assembly. */
export function buildAuthoredHead(){
 const D=authored(),root=new T.Group();root.name=asset.root.name;
 for(const q of asset.order)root.add(meshPart(D.get(q.part)!));return root;
}
export function authoredHeadInventory(){
 const D=authored();return {origin:copy(asset.origin),partIds:[...D.keys()],lowVertexIds:asset.low.labels.slice(),highVertexIds:asset.high.labels.slice(),headPartId:asset.high.positionPartId,poseIds:Object.keys(asset.controls)};
}
/** Authoring UI reads the actual accepted low mesh, not its historical
 * unsculpted seed or a regenerated proxy. */
export function authoredLowCage(){
 authored();return {vertices:asset.low.vertices.map(v=>v.slice()),faces:asset.low.faces.map(f=>f.slice()),labels:asset.low.labels.slice()};
}
