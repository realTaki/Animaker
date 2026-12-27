import {mkdir,writeFile} from 'node:fs/promises';import {join} from 'node:path';
import {makeBust} from '../../reference/manju/model.mjs';import {subdivideMesh} from '../../base/neutral-study/subdivide-quad.mjs';
import seed from '../../reference/manju/head-neck-coarse-seed.json' with {type:'json'};
import sculpt from '../../reference/manju/head-neck-direct.json' with {type:'json'};
const out=process.argv[2];await mkdir(out,{recursive:true});
for(const [n,m] of [['seed',seed],['direct',sculpt]])await writeFile(join(out,n+'-level2.json'),JSON.stringify(subdivideMesh(subdivideMesh(m))));
const head=makeBust({shape:'sculpt',hair:false,clothes:false,connected:true}).children.find(o=>o.name==='head').geometry;
await writeFile(join(out,'accepted-upper-reference.f32'),Buffer.from(head.attributes.position.array.buffer));
await writeFile(join(out,'accepted-upper-indices.u32'),Buffer.from(new Uint32Array(head.index.array).buffer));
