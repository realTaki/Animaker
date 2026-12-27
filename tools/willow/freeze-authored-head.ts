/** Offline source extraction only. Normal role assembly must consume the
 * authored record; it must not regenerate the legacy face to fill it. */
import * as T from 'three';
import {readFile,writeFile} from 'node:fs/promises';
import {createHash} from 'node:crypto';
import {buildHeadStudy} from '../../scratch/willow/model/head';
import cage from '../../scratch/willow/profile/head-expression-cage.json';
import jaw from '../../scratch/willow/profile/jaw-sculpt-deltas.json';
import eye from '../../scratch/willow/profile/eye-sculpt-deltas.json';
import blink from '../../scratch/willow/profile/blink-sculpt-deltas.json';
import {deterministicCageRefinement} from '../../base/neutral-study/cage-edit-propagation.mjs';
import {packArray,sparseExactDelta,validateAssetTopology} from '../../base/neutral-study/editable-asset.mjs';
const [output,prior]=process.argv.slice(2);if(!output||!prior)throw Error('Specify distinct private output path and accepted prior GLB');
const sha=(x:Uint8Array|string)=>createHash('sha256').update(x).digest('hex');
const priorSHA=sha(await readFile(prior));if(priorSHA!=='d930176e28ffb34fb78e628639938a0ff1d427bd4bb19ab6347f75052de478c4')throw Error('Unexpected accepted source asset');
const controls={neutral:{Joy:0,Blink:0,ClosedSmile:0,CalmGaze:0},Joy:{Joy:1},Blink:{Blink:1},ClosedSmile:{ClosedSmile:1},CalmGaze:{CalmGaze:1}};
function sculpt(v:number[][],ds:number[][]){const a=v.map(p=>p.slice());for(const d of ds)for(let k=0;k<3;k++)a[d[0]][k]+=d[k+1];return a;}
const deltas=[...jaw.deltas,...eye.deltas],neutral=sculpt(cage.neutral,deltas),joy=sculpt(cage.joy,deltas),blinking=sculpt(cage.neutral,[...deltas,...blink.deltas]);
const low={vertices:neutral,faces:cage.faces,labels:neutral.map((_,i)=>'willow-low-'+i)},lowBase=Float64Array.from(neutral.flat());
validateAssetTopology(low);
const lowEndpoints={Joy:sparseExactDelta(lowBase,Float64Array.from(joy.flat())),Blink:sparseExactDelta(lowBase,Float64Array.from(blinking.flat()))};
const high=deterministicCageRefinement(low,2);
const root=await buildHeadStudy(2,true),parts=[],order=[];let slot=0,headPartId='';
for(const o of root.children){
 if(!(o instanceof T.Mesh)||Array.isArray(o.material)||!o.geometry.index)throw Error('Unsupported actual source part '+o.name);
 const g=o.geometry,Material=o.material,kind=Material instanceof T.MeshBasicMaterial?'basic':Material instanceof T.MeshStandardMaterial?'standard':null;
 if(!kind||g.morphTargetsRelative)throw Error('Expected explicit absolute source endpoints and supported physical material');
 const attrRecords={},endpoints={},morphOrder={};
 for(const [k,a]of Object.entries(g.attributes)){
  if(!(a instanceof T.BufferAttribute)||!(a.array instanceof Float32Array)||a.normalized)throw Error('Unexpected typed actual source attribute '+o.name+':'+k);attrRecords[k]={itemSize:a.itemSize,normalized:a.normalized,values:packArray(a.array)};
 }
 for(const [k,list]of Object.entries(g.morphAttributes)){
  const base=g.attributes[k];if(!base||!(base.array instanceof Float32Array))throw Error('Unknown actual endpoint attribute');morphOrder[k]=[];
  for(const a of list){if(!(a instanceof T.BufferAttribute)||!(a.array instanceof Float32Array)||!(a.name in controls)||a.array.length!==base.array.length)throw Error('Invalid source endpoint '+o.name+' '+a.name);
   const endpoint=endpoints[a.name]??{attributes:{}};endpoint.attributes[k]=sparseExactDelta(base.array,a.array);endpoints[a.name]=endpoint;morphOrder[k].push(a.name);}
 }
 const id=String(slot++).padStart(2,'0')+':'+o.name;if(o.name==='Explicit low polygon head')headPartId=id;
 const props={color:Material.color.toArray(),side:Material.side,vertexColors:Material.vertexColors,opacity:Material.opacity,transparent:Material.transparent,depthWrite:Material.depthWrite,depthTest:Material.depthTest,alphaTest:Material.alphaTest,visible:Material.visible,name:Material.name,userData:Material.userData,...(kind==='standard'?{roughness:Material.roughness,metalness:Material.metalness}:{} )};
 const part={id,name:o.name,attributes:attrRecords,indices:packArray(g.index.array),endpoints,morphOrder,morphTargetsRelative:false,groups:g.groups.map(x=>({...x})),drawRange:{start:g.drawRange.start,count:Number.isFinite(g.drawRange.count)?g.drawRange.count:null},material:{kind,...props},transform:{position:o.position.toArray(),quaternion:o.quaternion.toArray(),scale:o.scale.toArray(),visible:o.visible},userData:o.userData};
 parts.push(part);order.push({part:id});
}
const hp=parts.find(p=>p.id===headPartId);if(!hp)throw Error('Missing actual authoritative high position');
const head=root.children.find(o=>o.name==='Explicit low polygon head') as T.Mesh;
const flat=high.faces.flatMap(f=>f.slice(1,-1).flatMap((_,i)=>[f[0],f[i+1],f[i+2]]));if(high.vertices.length!==head.geometry.attributes.position.count||flat.length!==head.geometry.index!.count||flat.some((x,i)=>x!==head.geometry.index!.array[i]))throw Error('Actual high topology is not the authored refined low index order');
const record={schema:'animaker-editable-role-head-v1',origin:{repository:'realTaki/Animaker',sourceCommit:'b135bd75ae94df09fc4b307f7f3d202e2ce81ce4',sourceAssetSHA256:priorSHA,units:'m',scope:'Actual accepted pre-skin physical Willow craniofacial assembly; exported through unchanged physical rig and role proportions, no private reference media'},root:{name:root.name},profile:{formal:'Willow-R46b-authored',subdivisionDepth:2,withOptics:true,absoluteMorphTargets:true,lowFrame:'prebind Y-up +Z forward',highOnlyEndpointControls:['ClosedSmile','CalmGaze']},controls,low,high:{faces:high.faces,labels:high.labels,positionPartId:headPartId},lowEndpoints,parts,order,restored:0};
// JSON numeric -0 is valid but JSON.stringify normally emits +0. Preserve
// exact authored low slots; do not duplicate the low points in another array.
const zeroMarker='__ANIMAKER_SIGNED_ZERO_8c9f__',token=JSON.stringify(zeroMarker);
if(JSON.stringify(record).includes(token))throw Error('Unexpected serialization marker collision');
const literal=JSON.stringify(record,(_k,v)=>typeof v==='number'&&Object.is(v,-0)?zeroMarker:v).split(token).join('-0');
await writeFile(output,literal+'\n');console.log(JSON.stringify({sourceAssetSHA:priorSHA,parts:parts.length,lowVertices:low.vertices.length,highVertices:high.vertices.length,highTriangles:flat.length/3,controls:Object.keys(controls),output}));
