import {makeOrbitalBust} from '../../reference/manju/semantic-face.mjs';
import {mkdir,writeFile} from 'node:fs/promises';import {join} from 'node:path';import assert from 'node:assert/strict';
const dest=process.argv[2];await mkdir(dest,{recursive:true});
const cfg={withMouth:true,withEars:true,earOffset:[.038,-.020],earFork:1,earRetopo:true,clothes:false};
for(const [kind,p] of [['neutral',{}],['blinkHalf',{eyeOpen:.28}],['blinkNear',{eyeOpen:.10}],['mouthSmall',{mouthOpen:1.4}],['mouthWide',{mouthOpen:2}]]){
 const old=makeOrbitalBust({...cfg,...p}),nu=makeOrbitalBust({...cfg,...p,faceSculpt:process.argv.includes('--face-balanced')?'balanced':!process.argv.includes('--eye-only'),eyeSculpt:process.argv.includes('--eye-sculpt')||process.argv.includes('--eye-only')}),A=old.root.children.find(x=>x.name==='head').geometry,B=nu.root.children.find(x=>x.name==='head').geometry;
 assert.equal(A.attributes.position.count,B.attributes.position.count);assert.deepEqual(A.index.array,B.index.array);
 const xyz=B.attributes.position,ix=B.index.array,vertices=Array.from({length:xyz.count},(_,i)=>[xyz.getX(i),xyz.getY(i),xyz.getZ(i)]),faces=Array.from({length:ix.length/3},(_,i)=>[ix[3*i],ix[3*i+1],ix[3*i+2]]);
 assert(vertices.every(v=>v.every(Number.isFinite)));await writeFile(join(dest,kind+'.json'),JSON.stringify({vertices,faces}));console.log(kind,vertices.length,faces.length)
}
