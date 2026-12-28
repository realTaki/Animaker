import {readFileSync,writeFileSync} from 'node:fs';
import {createHash} from 'node:crypto';
export const sha=x=>createHash('sha256').update(x).digest('hex');
export const json=(p,x)=>writeFileSync(p,JSON.stringify(x,null,2)+'\n');
export function rawGLB(path){
 const raw=readFileSync(path),n=raw.readUInt32LE(12),doc=JSON.parse(raw.toString('utf8',20,20+n)),start=28+n;
 if(raw.toString('ascii',0,4)!=='glTF'||raw.readUInt32LE(4)!==2||raw.readUInt32LE(8)!==raw.length||raw.readUInt32LE(start-4)!==0x004e4942)throw Error('Expected ordinary GLB');
 const ct={5121:Uint8Array,5123:Uint16Array,5125:Uint32Array,5126:Float32Array}, nt={SCALAR:1,VEC2:2,VEC3:3,VEC4:4,MAT4:16};
 function accessor(i,buffer=raw){
  const a=doc.accessors[i],v=doc.bufferViews[a.bufferView],C=ct[a.componentType],k=nt[a.type],off=start+(v.byteOffset??0)+(a.byteOffset??0),len=a.count*k;
  if(!C||!k||a.sparse||v.buffer!==0||(v.byteStride??C.BYTES_PER_ELEMENT*k)!==C.BYTES_PER_ELEMENT*k)throw Error('Unsupported ordinary contiguous accessor '+i);
  if((off+buffer.byteOffset)%C.BYTES_PER_ELEMENT!==0)throw Error('Unexpected alignment');
  return new C(buffer.buffer,buffer.byteOffset+off,len);
 }
 return {raw,doc,accessor,start,sha256:sha(raw),clip(name){const a=doc.animations.find(x=>x.name===name);if(!a)throw Error('clip');return a},names:doc.nodes.map(n=>n.name??'')};
}
