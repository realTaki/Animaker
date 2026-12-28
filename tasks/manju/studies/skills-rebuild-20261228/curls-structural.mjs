import fs from 'node:fs';
import {pathToFileURL} from 'node:url';
const R=process.argv[2], D=process.argv[3];
const {taperedLockData}=await import(pathToFileURL(R+'/base/neutral-study/swept-ribbon.mjs').href);
const C=5.90;
let result=[];
for (const s of [-1,1]){
 const side=s<0?'R':'L';
 const specs=[
 ['hair.outer-swept-curl.'+side,[[s*.46,C-1.00,-.10],[s*.51,C-1.27,-.06],[s*.65,C-1.48,-.018],[s*.76,C-1.47,.025],[s*.82,C-1.34,.055]],[[0,.09,.026],[.35,.112,.030],[.66,.10,.025],[.86,.045,.016],[1,0,0]]],
 ['hair.inner-swept-curl.'+side,[[s*.42,C-.96,-.22],[s*.51,C-1.24,-.18],[s*.61,C-1.43,-.13],[s*.72,C-1.40,-.075],[s*.75,C-1.28,-.02]],[[0,.053,.019],[.42,.063,.019],[.71,.045,.014],[.9,.018,.007],[1,0,0]]],
 ['hair.temple-swept-wing.'+side,[[s*.33,C-.23,.265],[s*.39,C-.37,.28],[s*.45,C-.48,.266],[s*.52,C-.55,.225],[s*.59,C-.51,.195]],[[0,.049,.016],[.35,.056,.019],[.66,.040,.013],[.9,.015,.006],[1,0,0]]],
 ];
 for(const [name,points,profile] of specs){
 try{
 const d=taperedLockData({kind:'centripetal-catmull-rom',points},[0,0,1],{profile,samples:19,archSteps:8,backSteps:2,section:'crescent',frame:'rmf'});
 result.push({name,points,profile,vertices:d.vertices,indices:d.indices,uv:d.uv,diagnostics:d.diagnostics});
 console.log(name,d.indices.length/3,JSON.stringify(d.diagnostics));
 }catch(e){console.error('FAILED',name,e.message);process.exitCode=1;}
 }
}
fs.writeFileSync(D+'/source-curl-geometry.json',JSON.stringify(result));
