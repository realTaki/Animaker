import {writeFile,mkdir} from 'node:fs/promises';import {join} from 'node:path';import {createHash} from 'node:crypto';
import {makeOrbitalGeometry} from '../../reference/manju/semantic-face.mjs';
const out=process.argv[2];if(!out)throw Error('Usage: export-semantic-cage.mjs OUTPUT_DIRECTORY');await mkdir(out,{recursive:true});
const d=makeOrbitalGeometry({withMouth:true,withEars:true,...(process.argv.includes('--ear-retopo')?{earOffset:[.038,-.020],earFork:1,earRetopo:true}:{})});
const lo={schema:'animaker-semantic-control-cage-v1',vertices:d.low.vertices,faces:d.low.faces,labels:d.low.labels};
const hi={schema:'animaker-semantic-refined-topology-v1',faces:d.high.faces,labels:d.high.labels};const X=new Float32Array(d.high.vertices.flat()),b=Buffer.from(X.buffer);
await writeFile(join(out,'semantic-low.json'),JSON.stringify(lo));await writeFile(join(out,'semantic-refined-topology.json'),JSON.stringify(hi));await writeFile(join(out,'semantic-refined-positions.f32'),b);
console.log({lowVertices:lo.vertices.length,lowFaces:lo.faces.length,highVertices:X.length/3,highFaces:hi.faces.length,positions_sha256:createHash('sha256').update(b).digest('hex')})
