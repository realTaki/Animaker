import fs from 'node:fs';import {pathToFileURL} from 'node:url';
const mod=await import(pathToFileURL(process.argv[2]).href);
const x=JSON.parse(fs.readFileSync(process.argv[3],'utf8'));
const q=mod.sweptRibbonData(x.rails,x.normal,{depth:.0075,samples:28,around:10});
if(q.vertices.length!==292||q.indices.length!==580*3)throw Error('exact stock sweep count mismatch');
fs.writeFileSync(process.argv[4],JSON.stringify(q));
