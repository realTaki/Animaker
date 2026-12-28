import fs from 'node:fs';
import {pathToFileURL} from 'node:url';
const src=process.argv[2];
const {taperedLockData}=await import(pathToFileURL(src+'/base/neutral-study/swept-ribbon.mjs'));
const guides=JSON.parse(fs.readFileSync('hair-guides.json','utf8'));
const out=[],errors=[];
for(const g of guides){
 try{
 const x=taperedLockData({kind:'centripetal-catmull-rom',points:g.points},g.normal,{profile:g.profile,samples:g.samples,archSteps:6,backSteps:2,section:'crescent',frame:'rmf'});
 out.push({name:g.name,color:g.color,inner:g.inner,P:x.vertices,F:x.indices,UV:x.uv,sections:x.sections,diagnostics:x.diagnostics});
 }catch(e){errors.push({name:g.name,error:String(e)});}
}
fs.writeFileSync('hair-meshes.json',JSON.stringify({locks:out,errors}));
console.log(JSON.stringify({locks:out.length,triangles:out.reduce((s,x)=>s+x.F.length/3,0),errors},null,2));
