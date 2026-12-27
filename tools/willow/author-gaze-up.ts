/** Append one actual camera-independent optical pose to the explicit role
 * source. Prior neutral/rest and all old relative records stay untouched. */
import fs from 'node:fs/promises';
import {createHash} from 'node:crypto';
import * as T from 'three';
import {unpackArray,applySparseDelta,sparseExactDelta} from '../../base/neutral-study/editable-asset.mjs';
import {neutralHead} from '../../scratch/willow/model/head';
import {projectedSampler} from '../../base/neutral-study/projected-anchor.mjs';
import {GAZE_UP,attachGazeUp} from '../../scratch/willow/model/gaze-up';
const [source,output,receipt]=process.argv.slice(2);if(!source||!output||!receipt||source===output)throw Error('Need separate prior source/output and receipt');
const buf=await fs.readFile(source),hash=(x:Uint8Array|string)=>createHash('sha256').update(x).digest('hex'),a=JSON.parse(buf.toString());if(hash(buf)!=='961e944c452050aa8ed3e538300b7baa7fd90d3a3278761410ea8cd4bd78d582')throw Error('Expected exact accepted eyelid candidate source');
const root=new T.Group();
for(const p of a.parts){
 if(!/^(Iris dark limbus|Iris blue|Pupil|Lower iris blush|Upper specular light) [-]?1$/.test(p.name))continue;
 const g=new T.BufferGeometry();g.setIndex(new T.BufferAttribute(unpackArray(p.indices),1));g.morphTargetsRelative=false;
 for(const[k,v]of Object.entries(p.attributes))g.setAttribute(k,new T.BufferAttribute(unpackArray(v.values),v.itemSize));
 for(const[k,order]of Object.entries(p.morphOrder))g.morphAttributes[k]=order.map(name=>{const attr=new T.BufferAttribute(applySparseDelta(g.getAttribute(k).array,p.endpoints[name].attributes[k]),g.getAttribute(k).itemSize);attr.name=name;return attr;});
 const mesh=new T.Mesh(g,new T.MeshBasicMaterial());mesh.name=p.name;root.add(mesh);
}
attachGazeUp(root,projectedSampler(neutralHead(2,false)));
const changes=[];
for(const o of root.children){
 if(!(o instanceof T.Mesh)||!(o.morphTargetDictionary&&GAZE_UP in o.morphTargetDictionary))continue;
 const p=a.parts.find(p=>p.name===o.name);if(!p||GAZE_UP in p.endpoints)throw Error('Missing unique actual optical root');p.endpoints[GAZE_UP]={attributes:{}};
 for(const k of ['position','normal']){
  const P=unpackArray(p.attributes[k].values),A=o.geometry.getAttribute(k),M=o.geometry.morphAttributes[k].find(x=>x.name===GAZE_UP);if(!M||!Buffer.from(P.buffer).equals(Buffer.from(A.array.buffer,A.array.byteOffset,A.array.byteLength)))throw Error('Actual optical base does not match accepted source');p.morphOrder[k].push(GAZE_UP);p.endpoints[GAZE_UP].attributes[k]=sparseExactDelta(P,M.array);
 }changes.push(p.name);
}
if(changes.length!==10)throw Error('Expected actual ten optical targets');
a.controls.neutral[GAZE_UP]=0;a.controls[GAZE_UP]={[GAZE_UP]:1};a.profile.highOnlyEndpointControls.push(GAZE_UP);a.profile.formal='Willow-R49-physical-upward-gaze';a.profile.gaze={priorSourceSHA256:hash(buf),roleChartTravelM:.006,scope:'Ten actual physical optical layers move along fixed eye seat; no camera or source image'};
const marker='__ANIMAKER_SIGNED_ZERO_8c9f__',token=JSON.stringify(marker);if(JSON.stringify(a).includes(token))throw Error('Unexpected serialization marker collision');
const literal=JSON.stringify(a,(_k,v)=>typeof v==='number'&&Object.is(v,-0)?marker:v).split(token).join('-0')+'\n';await fs.writeFile(output,literal);await fs.writeFile(receipt,JSON.stringify({priorSourceSHA256:hash(buf),sourceSHA256:hash(literal),parts:changes},null,2));console.log(changes);
