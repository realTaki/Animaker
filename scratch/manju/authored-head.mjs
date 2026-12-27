import * as T from 'three';import asset from './head-authoring-r77.json' with {type:'json'};
import {makeConnectedUniform} from './model.mjs';
import {unpackArray,applySparseDelta,validateAssetTopology} from '../../base/neutral-study/editable-asset.mjs';
import {subdivisionLabels,topologyReport} from './adapters/neutral-study/semantic-patch.mjs';
import {MANJU_AUTHORING_PROFILE,MANJU_POSE_CONTROLS,isManjuAuthoringProfile} from './role-profile.mjs';
const copy=x=>JSON.parse(JSON.stringify(x)),triples=a=>Array.from({length:a.length/3},(_,i)=>[a[3*i],a[3*i+1],a[3*i+2]]);
let stable;
function authoring(){
 if(stable)return stable;
 if(asset.schema!=='animaker-editable-role-head-v1'||!isManjuAuthoringProfile(asset.profile)||JSON.stringify(asset.controls)!==JSON.stringify(MANJU_POSE_CONTROLS)||!Number.isInteger(asset.restored)||asset.restored<0)throw Error('Unexpected authored Manju profile');
 const parts=new Map();for(const p of asset.parts){if(parts.has(p.id))throw Error('Duplicate authored part ID');const attributes=Object.fromEntries(Object.entries(p.attributes).map(([k,r])=>[k,{...r,base:unpackArray(r.values)}])),indices=unpackArray(p.indices),count=attributes.position?.base.length/3;if(!(attributes.position?.base instanceof Float32Array)||attributes.position.itemSize!==3||!Number.isInteger(count)||count<3||!(indices instanceof Uint16Array||indices instanceof Uint32Array)||indices.length%3||indices.some(i=>i>=count))throw Error('Invalid authored indexed part '+p.id);for(const [k,a] of Object.entries(attributes))if(!(a.base instanceof Float32Array)||!Number.isInteger(a.itemSize)||a.itemSize<1||a.base.length!==count*a.itemSize||a.normalized)throw Error('Invalid authored attribute '+k);parts.set(p.id,{...p,attributes,indices});}
 const head=parts.get(asset.high.positionPartId);if(!head||head.name!=='head')throw Error('Missing authoritative head position part');const high={vertices:triples(head.attributes.position.base),faces:asset.high.faces,labels:asset.high.labels};validateAssetTopology(asset.low);validateAssetTopology(high);const labels=subdivisionLabels(asset.low);if(labels.length!==high.labels.length||labels.some((s,i)=>s!==high.labels[i]))throw Error('Authored low/high semantic descendants changed');const flat=high.faces.flatMap(f=>f.slice(1,-1).flatMap((_,i)=>[f[0],f[i+1],f[i+2]]));if(flat.length!==head.indices.length||flat.some((x,i)=>x!==head.indices[i]))throw Error('Authored high face/index identity changed');const order=asset.order.filter(q=>q.part).map(q=>q.part);if(order.length!==parts.size||new Set(order).size!==parts.size||order.some(x=>!parts.has(x)))throw Error('Invalid authored part order');
 const lowReport=topologyReport(asset.low),report=topologyReport(high);for(const t of [lowReport,report])if(t.components!==1||t.nonManifold||t.misoriented||t.boundaryLoops.length!==4)throw Error('Invalid authored semantic mesh');stable={parts,head,lowReport,report,lowBase:Float64Array.from(asset.low.vertices.flat())};return stable;
}
function makePart(p,key){
 const g=new T.BufferGeometry(),ep=p.endpoints[key];for(const [k,a] of Object.entries(p.attributes)){const v=ep?.attributes[k]?applySparseDelta(a.base,ep.attributes[k]):a.base.slice();g.setAttribute(k,new T.BufferAttribute(v,a.itemSize,a.normalized));}g.setIndex(new T.BufferAttribute(p.indices.slice(),1));for(const x of p.groups)g.addGroup(x.start,x.count,x.materialIndex);g.setDrawRange(p.drawRange.start,p.drawRange.count??Infinity);g.computeBoundingSphere();
 const m=p.material,material=new T.MeshBasicMaterial({color:new T.Color().fromArray(m.color),side:m.side,vertexColors:m.vertexColors,opacity:m.opacity,transparent:m.transparent,depthWrite:m.depthWrite,depthTest:m.depthTest,alphaTest:m.alphaTest,visible:m.visible,name:m.name,userData:copy(m.userData)}),mesh=new T.Mesh(g,material),t=ep?.transform??p.transform;mesh.name=p.name;mesh.userData=copy(p.userData);mesh.position.fromArray(t.position);mesh.quaternion.fromArray(t.quaternion);mesh.scale.fromArray(t.scale);mesh.visible=t.visible;return mesh;
}
// The accepted role uses one authoritative explicit identity. Four sampled
// endpoint shapes are reconstructed by exact typed deltas. Ordinary glTF
// animations interpolate/mix these after export; no view-dependent geometry.
export function makeAuthoredHead({clothes=true,eyeOpen=1,mouthOpen=1}={}){
 const key=Object.entries(MANJU_POSE_CONTROLS).find(([,p])=>p.eyeOpen===eyeOpen&&p.mouthOpen===mouthOpen)?.[0];if(!key)throw Error('Use an authored facial endpoint or the ordinary exported morph mixer');const D=authoring(),root=new T.Group();root.name=asset.root.name;const uniform=clothes?makeConnectedUniform():null;
 for(const q of asset.order){if(q.part){root.add(makePart(D.parts.get(q.part),key));continue;}if(!clothes)continue;const o=uniform.children[0];if(!o||o.name!==q.garment)throw Error('Actual garment slot identity changed');root.add(o);}
 // Moving each child into the new group removes it from uniform.children;
 // consequently every consumed garment comes from the first remaining slot.
 if(clothes&&uniform.children.length!==0)throw Error('Unconsumed actual garments');
 const h=root.getObjectByName('head').geometry.attributes.position.array,lo=key==='neutral'?D.lowBase.slice():applySparseDelta(D.lowBase,asset.lowEndpoints[key]);const low={vertices:triples(lo),faces:asset.low.faces.map(f=>f.slice()),labels:asset.low.labels.slice()},high={vertices:triples(h),faces:asset.high.faces.map(f=>f.slice()),labels:asset.high.labels.slice()};return {root,data:{low,high,lowReport:D.lowReport,report:D.report,restored:asset.restored}};
}
// Stable vertex labels, logical part IDs and low/high quads are authoring
// metadata. They are not injected into mesh extras, preserving portable
// asset semantics. Local sculpt tooling can bind to these persisted IDs.
export function authoredHeadInventory(){const D=authoring();return {origin:copy(asset.origin),partIds:[...D.parts.keys()],lowVertexIds:asset.low.labels.slice(),highVertexIds:asset.high.labels.slice(),headPartId:asset.high.positionPartId,poseIds:Object.keys(asset.controls)};}
