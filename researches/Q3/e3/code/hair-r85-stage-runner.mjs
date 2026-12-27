import {makeOrbitalBust} from '../animaker-manju-62/reference/manju/semantic-face.mjs';
import {bakePortableBackfaces} from '../animaker-manju-62/base/neutral-study/glb-compat.mjs';
import {makeLayeredHair} from './hair-r85-layer-stage-private.mjs';
import {readFile,writeFile} from 'node:fs/promises';import assert from 'node:assert/strict';
globalThis.__hairStages=[];
const defaults={withMouth:true,withEars:true,clothes:true,cheekStudy:true,jawStudy:true,neckToneStudy:'short',jawInkStudy:true,faceSculpt:'balanced',eyeSculpt:'faceted',eyeInkStudy:'faceted',earLobeStudy:'rim',earInkStudy:'topology',earOffset:[.038,-.020],earFork:1,earRetopo:true};
const source=makeOrbitalBust(defaults).root;bakePortableBackfaces(source);
const frozenHead=makeOrbitalBust({...defaults,cheekStudy:false,jawStudy:false,neckToneStudy:false,jawInkStudy:false,eyeSculpt:true,eyeInkStudy:false,earLobeStudy:false,earInkStudy:false,clothes:false}).root.children.find(x=>x.name==='head').geometry;
const frozenSideHead=makeOrbitalBust({...defaults,cheekStudy:false,jawStudy:false,neckToneStudy:false,jawInkStudy:false,clothes:false}).root.children.find(x=>x.name==='head').geometry;
const L=makeLayeredHair({fringeStudy:'observed67',fringeFlow:'groom-safe',crownForm:'observed75',fringeTaper:'shifted',glintStudy:'satin',frontLockShape:'collar-clear',rearReturnShape:'short-return',headGeometry:frozenHead,garmentRoot:source,sideHeadGeometry:frozenSideHead});
const D=process.env.MANJU_E3_WORKDIR,A=JSON.parse(await readFile(D+'/rear85-final-audit/mesh-audit-input.json','utf8'));assert.equal(L.records.length,73);
for(const [i,h]of L.records.entries()){assert.equal(h.name,A.names[i]);let a=h.mesh.geometry.attributes.position.array,b=Float32Array.from(A.P[i].flat());assert.deepEqual(a,b,h.name);assert.deepEqual(Array.from(h.mesh.geometry.index.array),A.F[i].flat(),h.name);}
const maxTurn=q=>{const v=q.center,d=v.slice(1).map((p,i)=>p.map((x,k)=>x-v[i][k])),u=d.map(p=>{const m=Math.hypot(...p);return p.map(x=>x/m)});const a=u.slice(1).map((p,i)=>Math.acos(Math.max(-1,Math.min(1,p.reduce((s,x,k)=>s+x*u[i][k],0))))*180/Math.PI);const b=a.slice(2,-4),m=Math.max(...b);return {max:m,at:b.indexOf(m)+3};};
const rows=globalThis.__hairStages.map(q=>({...q,...maxTurn(q)}));
await writeFile(D+'/hair-r85-stage-trace.json',JSON.stringify({scope:'exact recovered all 73 P/I from ordinary R85 audit; snapshots source-derived role generation; no formal repo change',exact73:true,rows}));for(const n of ['rear mantle lock 8','rear mantle lock 7','rear mantle lock 0','rear crossing lock right','inner rose curtain ribbon 10'])console.log(n,rows.filter(q=>q.name===n).map(q=>[q.tag,q.max.toFixed(2),q.at]));
