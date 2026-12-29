import fs from 'node:fs';
import {GLTFLoader} from 'three/examples/jsm/loaders/GLTFLoader.js';
import crypto from 'node:crypto';
const sha=x=>crypto.createHash('sha256').update(x).digest('hex'), receipt={};
for(const arm of ['A','B']){
 const raw=fs.readFileSync(`candidate-private/${arm}-native.glb`),array=raw.buffer.slice(raw.byteOffset,raw.byteOffset+raw.byteLength);
 const scene=await new Promise((ok,err)=>new GLTFLoader().parse(array,'',ok,err));
 const ms=[];scene.scene.traverse(m=>{if(m.isMesh)ms.push(m)});
 if(ms.length!==1)throw Error('native gLTF not one mesh');
 const g=ms[0].geometry,V=g.attributes.position.count,T=g.index.count/3;
 if(V!==3052||T!==6020||!g.attributes.position.array.every(Number.isFinite)||!g.attributes.normal.array.every(Number.isFinite))throw Error('bad native R geometry');
 receipt[arm]={V,T,positionFinite:true,normalFinite:true,attrs:Object.keys(g.attributes),position_sha256:sha(Buffer.from(g.attributes.position.array.buffer,g.attributes.position.array.byteOffset,g.attributes.position.array.byteLength)),index_sha256:sha(Buffer.from(g.index.array.buffer,g.index.array.byteOffset,g.index.array.byteLength)),glb_sha256:sha(raw)};
}
if(receipt.A.index_sha256!==receipt.B.index_sha256)throw Error('unexpected indices');
fs.writeFileSync('stock-node-receipt.json',JSON.stringify(receipt,null,2));
console.log(receipt);
