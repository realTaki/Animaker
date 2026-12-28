import fs from 'node:fs';
import {pathToFileURL} from 'node:url';
const args=JSON.parse(fs.readFileSync(0,'utf8'));
const {softNormals}=await import(pathToFileURL(process.argv[2]).href);
const {P,N,center,radii,mask}=args;
console.log(JSON.stringify({B:softNormals(P,N,{center,radii,mask:(p,i)=>mask[i]}),C:softNormals(P,N,{center,radii,mask:(p,i)=>.5*mask[i]})}));
