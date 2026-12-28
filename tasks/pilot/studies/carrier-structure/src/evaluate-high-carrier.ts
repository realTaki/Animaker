import {writeFileSync,readFileSync} from 'node:fs';
import * as T from 'three';
import cage from './tasks/pilot/profile/pilot-neutral-quads.json';
import profile from './tasks/pilot/profile/pilot-fixed-orbit.json';
import {authoredTemple} from './tasks/pilot/model/temporal-rest';
import {artOrbitPoint} from './tasks/pilot/model/optical-rest';
import {authoredMalar} from './tasks/pilot/model/malar-rest';
import {fittedOralCage,oralRestPoint} from './tasks/pilot/model/oral-rest';
import {nasalRestPoint} from './tasks/pilot/model/nasal-rest';
import {evaluateCage} from './tasks/pilot/adapters/model/editable-cage';
import {meshPatch} from './tasks/pilot/adapters/model/subdivision-patch';
const fitted=cage.vertices.map(p=>artOrbitPoint(...authoredTemple.point(p[0],p[1],p[2])));
const cheeks=fitted.map(authoredMalar);
const rest=fittedOralCage(cheeks,cage.loops['Oral.seam']).map(nasalRestPoint);
const open=cheeks.map(oralRestPoint).map(nasalRestPoint);
const cfg=JSON.parse(readFileSync('study/high-carrier-control.json','utf8'));
const map=new Map<number,number>(cfg.deltaZMetres);

const lipDelta=new Map<number,number[]>(),group=cage.loops['Oral.seam'],mouth=profile.mouthTopology,h=mouth.radiusXmm*.001*.8515625,cy=1.4345+.038;
for(let j=1;j<group.length;j++)for(let k=0;k<group[j].length;k++){
 const id=group[j][k],x=cage.vertices[id][0],night=cy-.00101*Math.min(1,(x/h)**2),orig=cage.vertices[group[0][k]];
 const lower=T.MathUtils.smoothstep(night-orig[1],-.002,.002),w=1-T.MathUtils.smoothstep(Math.abs(x)/h,.72,1.);
 lipDelta.set(id,[0,-mouth.editableMaximumOpeningMm*.001*lower*w*[0,.08,.26,.52,.94,1.,.94][j],0]);}
function output(deform:boolean){
 const a=evaluateCage({...cage,vertices:rest},1),b=evaluateCage({...cage,vertices:open},1,lipDelta);
 function read(e:typeof a){
  const v=e.vertices.map((p,i)=>[p[0],p[1],p[2]+(deform?(map.get(i)??0):0)] as [number,number,number]);
  const m=meshPatch({vertices:v,faces:e.quads});
  return {P:new Float32Array(m.position),N:new Float32Array(m.normal),I:m.index}
 }
 const aa=read(a),bb=read(b);
 const posDelta=new Float32Array(aa.P.length),normalDelta=new Float32Array(aa.N.length);
 for(let k=0;k<aa.P.length;k++){posDelta[k]=bb.P[k]-aa.P[k];normalDelta[k]=bb.N[k]-aa.N[k];}
 return {P:Array.from(aa.P),N:Array.from(aa.N),I:aa.I,morphP:Array.from(posDelta),morphN:Array.from(normalDelta)}
}
writeFileSync('study/high-carrier-export-arrays.json',JSON.stringify({baseline:output(false),candidate:output(true)}));
