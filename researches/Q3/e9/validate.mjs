import {readFileSync,writeFileSync} from 'node:fs';
import {join,dirname} from 'node:path';
import {createHash} from 'node:crypto';
import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js';
const file=process.argv[2],rec=JSON.parse(readFileSync(file,'utf8')),folder=dirname(file),rows=[];
const sha=b=>createHash('sha256').update(b).digest('hex');
for(const a of rec.exports){
 const bytes=readFileSync(join(folder,a.glb));if(sha(bytes)!==a.sha256)throw Error('GLB SHA mismatch');
 const raw=bytes.buffer.slice(bytes.byteOffset,bytes.byteOffset+bytes.byteLength);const model=await new GLTFLoader().parseAsync(raw,'');let cnt=0;
 model.scene.traverse(m=>{
   if(!m.isMesh)return;const e=a.nodes[m.name];if(!e)throw Error('unexpected mesh '+m.name);
   const p=m.geometry.attributes.position.array,i=m.geometry.index.array,u=m.geometry.attributes.uv.array;
   const arr=x=>Buffer.from(x.buffer,x.byteOffset,x.byteLength);
   if(p.length!==3*e.V||i.length!==3*e.T||sha(arr(p))!==e.P_sha256||sha(arr(i))!==e.I_sha256||sha(arr(u))!==e.UV_sha256)throw Error('actual mismatch '+m.name);
   if((m.material.side===2)!==(a.arm==='B'))throw Error('side mismatched');cnt++;
 });if(cnt!==Object.keys(a.nodes).length)throw Error('node shortage');
 rows.push({arm:a.arm,glb_sha256:a.sha256,actual_node_count:cnt,P_I_UV_exact:true,material_side_exact:true});
}
const res={input_sha256:sha(readFileSync(file)),rows};const path=join(folder,file.includes('native-reference')?'native-readback.json':'candidate-readback.json');writeFileSync(path,JSON.stringify(res,null,2)+'\n');console.log(res,sha(readFileSync(path)));
