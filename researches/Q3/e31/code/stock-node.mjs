import fs from 'node:fs';import {GLTFLoader} from 'three/examples/jsm/loaders/GLTFLoader.js';import crypto from 'node:crypto';
const sha=x=>crypto.createHash('sha256').update(x).digest('hex'),receipt={};
for(const k of [9,13])for(const a of ['initial','A','B']){
 const raw=fs.readFileSync(`native-export-private/id${k}-${a}.glb`),b=raw.buffer.slice(raw.byteOffset,raw.byteOffset+raw.byteLength);
 const s=await new Promise((ok,err)=>new GLTFLoader().parse(b,'',ok,err));let ms=[];s.scene.traverse(m=>{if(m.isMesh)ms.push(m)});
 if(ms.length!==1)throw Error('expected one actual lock');
 const g=ms[0].geometry,V=g.attributes.position.count,T=g.index.count/3;if(V!==130||T!==256||!g.attributes.position.array.every(Number.isFinite)||!g.attributes.normal.array.every(Number.isFinite))throw Error('bad native lock');
 receipt[`${k}/${a}`]={glbSha:sha(raw),V,T,indexSha:sha(Buffer.from(g.index.array.buffer,g.index.array.byteOffset,g.index.array.byteLength)),positionFinite:true,normalFinite:true};
}
fs.writeFileSync('stock-node-receipt.json',JSON.stringify(receipt,null,2));console.log(JSON.stringify(receipt));
