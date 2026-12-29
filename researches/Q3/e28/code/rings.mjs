/** Existing exact Animake brush-ring/sweep operator: horizontal signed source section, no hidden truth. */
import fs from 'node:fs';
import {pathToFileURL} from 'node:url';
import path from 'node:path';
if (!process.env.ANIMAKE_REPO) throw Error('Set ANIMAKE_REPO');
const {brushRing}=await import(pathToFileURL(path.join(process.env.ANIMAKE_REPO,'base/model/brush-math.mjs')).href);
const input=JSON.parse(fs.readFileSync(0,'utf8'));
const frame={width:[1,0,0],depth:[0,0,1],tangent:[0,-1,0]};
const polygon=Array.from({length:8},(_,i)=>[Math.cos(2*Math.PI*i/8),Math.sin(2*Math.PI*i/8)]);
const out={};for(const [k,r]of Object.entries(input)){
 if(r.centers.length!==30||r.half.length!==30)throw new Error('exact30 ring roster');
 const rings=r.centers.flatMap((p,i)=>brushRing(p,frame,polygon,r.half[i][0],r.half[i][1]));
 const ends=[r.centers[0],r.centers.at(-1)].flatMap(p=>brushRing(p,frame,polygon,0,0));
 if(rings.length!==240||ends.length!==2)throw new Error('wrong point count');
 out[k]=[...rings,...ends];
}
process.stdout.write(JSON.stringify(out));
