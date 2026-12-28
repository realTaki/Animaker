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
const fitted=cage.vertices.map(p=>artOrbitPoint(...authoredTemple.point(p[0],p[1],p[2])));
const cheeks=fitted.map(authoredMalar);
const rest=fittedOralCage(cheeks,cage.loops['Oral.seam']).map(nasalRestPoint);
const open=cheeks.map(oralRestPoint).map(nasalRestPoint);
const cfg=JSON.parse(readFileSync('study/jaw-control.json','utf8'));
const map=new Map<number,number[]>(cfg.deltaXYZMetres);
const adjust=(p:number[][])=>p.map((v,i)=>v.map((x,k)=>x+(map.get(i)?.[k]??0)));
const lipDelta=new Map<number,number[]>(),group=cage.loops['Oral.seam'],mouth=profile.mouthTopology,h=mouth.radiusXmm*.001*.8515625,cy=1.4345+.038;
for(let j=1;j<group.length;j++)for(let k=0;k<group[j].length;k++){
 const id=group[j][k],x=cage.vertices[id][0],night=cy-.00101*Math.min(1,(x/h)**2),orig=cage.vertices[group[0][k]];
 const lower=T.MathUtils.smoothstep(night-orig[1],-.002,.002),w=1-T.MathUtils.smoothstep(Math.abs(x)/h,.72,1.);
 lipDelta.set(id,[0,-mouth.editableMaximumOpeningMm*.001*lower*w*[0,.08,.26,.52,.94,1.,.94][j],0]);}
function output(P:number[][],O:number[][]){
 const a=evaluateCage({...cage,vertices:P},1).geometry,b=evaluateCage({...cage,vertices:O},1,lipDelta).geometry;
 const p=a.getAttribute('position').array, n=a.getAttribute('normal').array,op=b.getAttribute('position').array,on=b.getAttribute('normal').array;
 const posDelta=new Float32Array(p.length),normalDelta=new Float32Array(n.length);
 for(let k=0;k<p.length;k++){posDelta[k]=op[k]-p[k];normalDelta[k]=on[k]-n[k];}
 return {P:Array.from(p),N:Array.from(n),I:Array.from(a.index!.array),morphP:Array.from(posDelta),morphN:Array.from(normalDelta)}
}
writeFileSync('study/jaw-export-arrays.json',JSON.stringify({baseline:output(rest,open),candidate:output(adjust(rest),adjust(open))}));
