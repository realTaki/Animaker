import fs from 'node:fs';import {GLTFLoader} from 'three/examples/jsm/loaders/GLTFLoader.js';import crypto from 'node:crypto';
const sha=x=>crypto.createHash('sha256').update(x).digest('hex'), receipt={};
for(const arm of ['A','B']){
 const raw=fs.readFileSync(`candidate-private/${arm}.glb`),a=raw.buffer.slice(raw.byteOffset,raw.byteOffset+raw.byteLength);
 const s=await new Promise((ok,err)=>new GLTFLoader().parse(a,'',ok,err));let ms=[];s.scene.traverse(m=>{if(m.isMesh)ms.push(m)});
 if(ms.length!==2)throw Error('expected separate leaves');
 const p=ms.map(m=>{const g=m.geometry,V=g.attributes.position.count,T=g.index.count/3;if(V!==66||T!==128||!g.attributes.position.array.every(Number.isFinite)||!g.attributes.normal.array.every(Number.isFinite))throw Error('bad native leaf');return {V,T,indexSha:sha(Buffer.from(g.index.array.buffer,g.index.array.byteOffset,g.index.array.byteLength)),positionFinite:true,normalFinite:true}});receipt[arm]={glbSha:sha(raw),parts:p,totalT:256};
}
fs.writeFileSync('stock-node-receipt.json',JSON.stringify(receipt,null,2));console.log(JSON.stringify(receipt));
