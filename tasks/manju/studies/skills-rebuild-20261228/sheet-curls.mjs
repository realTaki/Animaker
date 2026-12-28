import fs from 'node:fs';
import {pathToFileURL} from 'node:url';
const R=process.argv[2], D=process.argv[3];
const {taperedLockData}=await import(pathToFileURL(R+'/base/neutral-study/swept-ribbon.mjs').href);
const C=5.90;
let result=[];
for (const s of [-1,1]){
 const side=s<0?'R':'L';
 const specs=[
 ['hair.outer-swept-curl.'+side,[[s*.43,C-.98,-.365],[s*.51,C-1.24,-.37],[s*.68,C-1.49,-.365],[s*.83,C-1.49,-.34],[s*.91,C-1.32,-.29]],[[0,.09,.026],[.35,.112,.030],[.66,.10,.025],[.86,.045,.016],[1,0,0]]],
 ['hair.inner-swept-curl.'+side,[[s*.42,C-.94,-.41],[s*.50,C-1.20,-.415],[s*.65,C-1.38,-.39],[s*.78,C-1.36,-.36],[s*.84,C-1.23,-.32]],[[0,.053,.019],[.42,.063,.019],[.71,.045,.014],[.9,.018,.007],[1,0,0]]],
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
