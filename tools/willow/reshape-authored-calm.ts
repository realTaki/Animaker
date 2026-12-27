/** Actual accepted explicit morph source update. Only skin/lid parts that
 * already have real Blink and Calm endpoints move. No view/camera input. */
import * as T from 'three';
import {readFile,writeFile} from 'node:fs/promises';
import {createHash} from 'node:crypto';
import {unpackArray,applySparseDelta,sparseExactDelta} from '../../base/neutral-study/editable-asset.mjs';
import {calmTransform,calmBlinkWeight} from '../../scratch/willow/model/calm-gaze';
const [source,profile,upper,lower,output,report]=process.argv.slice(2);if(!source||!profile||!output||source===output||!report)throw Error('Require accepted separate source/output and report');
const raw=await readFile(source),record=JSON.parse(raw.toString()),form=JSON.parse(await readFile(profile,'utf8')),params=form.parameters,blink=Number(upper),lo=Number(lower);const next={...params,baseBlinkUpper:blink,baseBlinkLower:lo,blinkBlendHalfWidth:.012};
const digest=(b:Uint8Array|string)=>createHash('sha256').update(b).digest('hex'),bytes=(a:ArrayBufferView)=>Buffer.from(a.buffer,a.byteOffset,a.byteLength);
if(digest(raw)!=='e544b85dbf0c3ef1f88b831c5efa64932aa8e87d19d6fd0c103626b7c47d7967'||params.baseBlink!==.22||!(blink>.22&&blink<.65&&lo>=0&&lo<=.22))throw Error('Accepted prior morph source and narrow physical blink range required');
const changes=[];
for(const p of record.parts){
 if(!p.endpoints.CalmGaze||!p.endpoints.Blink)continue;
 const P=unpackArray(p.attributes.position.values),N=unpackArray(p.attributes.normal.values),B=applySparseDelta(P,p.endpoints.Blink.attributes.position),C=applySparseDelta(P,p.endpoints.CalmGaze.attributes.position),I=unpackArray(p.indices);
 function samples(q){const x=new Float32Array(P.length),v=new T.Vector3(),b=new T.Vector3();for(let i=0;i<P.length/3;i++){
   v.fromArray(P,3*i);v.lerp(b.fromArray(B,3*i),calmBlinkWeight(v.y,q));calmTransform(v,q).toArray(x,3*i);
  }return x;}
 const old=samples(params);if(!bytes(old).equals(bytes(C)))throw Error('Prior explicit Calm endpoint not regenerated exactly: '+p.name);
 const moved=samples(next),g=new T.BufferGeometry();g.setAttribute('position',new T.BufferAttribute(moved,3));g.setIndex(new T.BufferAttribute(I,1));g.computeVertexNormals();g.normalizeNormals();const normal=g.getAttribute('normal').array;
 let movedCount=0,max=0;for(let i=0;i<P.length/3;i++){const d=Math.hypot(moved[3*i]-C[3*i],moved[3*i+1]-C[3*i+1],moved[3*i+2]-C[3*i+2]);if(d>0)movedCount++;max=Math.max(d,max);}
 p.endpoints.CalmGaze.attributes.position=sparseExactDelta(P,moved);p.endpoints.CalmGaze.attributes.normal=sparseExactDelta(N,normal);changes.push({name:p.name,movedCount,maxM:max,oldSHA:digest(bytes(C)),newSHA:digest(bytes(moved))});
}
if(changes.length!==7)throw Error('Expected exact seven real skin/eyelid, fold and eyebrow parts');
record.profile.formal='Willow-R48b-authored-relaxed-lids';record.profile.edit={priorSourceSHA256:digest(raw),scope:'Actual optional CalmGaze skin/eyelid/fold/brow moves along previously verified physical Blink correspondences; all neutral and older targets, iris and white, rig and curve fixed.',baseBlinkBefore:params.baseBlink,baseBlinkUpper:blink,baseBlinkLower:lo,blinkBlendHalfWidth:.012};
const marker='__ANIMAKER_SIGNED_ZERO_8c9f__',token=JSON.stringify(marker);if(JSON.stringify(record).includes(token))throw Error('Unexpected serialization marker collision');
const literal=JSON.stringify(record,(_k,v)=>typeof v==='number'&&Object.is(v,-0)?marker:v).split(token).join('-0')+'\n';await writeFile(output,literal);
await writeFile(report,JSON.stringify({priorSourceSHA256:digest(raw),candidateSourceSHA256:digest(literal),blink,lo,changes},null,2)+'\n');console.log(JSON.stringify({blink,changes}));
