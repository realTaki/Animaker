/** Offline Node-only GLB packaging. Bake a chart paint function to standard
 * PNG + glTF UVs without a DOM/canvas. Preserve the original metric chart in
 * TEXCOORD_1 for authoring; the renderer only needs a normal glTF loader. */
import {deflateSync} from 'node:zlib';
const u32=(x:number)=>{const b=Buffer.alloc(4);b.writeUInt32BE(x);return b;};
const lut=Array.from({length:256},(_,i)=>{for(let j=0;j<8;j++)i=i&1?0xedb88320^(i>>>1):i>>>1;return i>>>0;});
function chunk(tag:string,data:Buffer){const body=Buffer.concat([Buffer.from(tag),data]);let c=0xffffffff;for(const n of body)c=lut[(c^n)&255]^(c>>>8);return Buffer.concat([u32(data.length),body,u32((c^0xffffffff)>>>0)]);}
export function paintPNG(size:number,bounds:number[],paint:(x:number,y:number)=>number[]){
 if(size<16||size>2048||!Number.isInteger(size))throw Error('Invalid pigment size');
 const [x0,y0,x1,y1]=bounds,raw=Buffer.alloc(size*(size*3+1));let i=0;for(let y=0;y<size;y++){i++;for(let x=0;x<size;x++){
 const c=paint(x0+(x+.5)/size*(x1-x0),y1-(y+.5)/size*(y1-y0));for(let k=0;k<3;k++)raw[i++]=Math.round(255*Math.max(0,Math.min(1,c[k])));}}
 return Buffer.concat([Buffer.from([137,80,78,71,13,10,26,10]),chunk('IHDR',Buffer.concat([u32(size),u32(size),Buffer.from([8,2,0,0,0])])),chunk('IDAT',deflateSync(raw,{level:9})),chunk('IEND',Buffer.alloc(0))]);
}
export function embedChartPaint(bin:Buffer,predicate:(node:any)=>boolean,paint:(x:number,y:number)=>number[],size=512,slot:0|1=0){
 const jlen=bin.readUInt32LE(12),G=JSON.parse(bin.subarray(20,20+jlen).toString()),B=bin.subarray(28+jlen);
 const picks: any[]=[];for(const node of G.nodes??[])if(node.mesh!==undefined && predicate(node))for(const p of G.meshes[node.mesh].primitives)if(!picks.includes(p))picks.push(p);
 if(!picks.length)throw Error('No optic primitive to bake');
 const arrays=picks.map(p=>{const a=G.accessors[p.attributes['TEXCOORD_'+slot]],v=G.bufferViews[a.bufferView];if(a.type!=='VEC2'||a.componentType!==5126||v.buffer!==0)throw Error('Unsupported chart coordinates');
 const stride=v.byteStride??8,off=(a.byteOffset??0)+(v.byteOffset??0);return Array.from({length:a.count},(_,i)=>[B.readFloatLE(off+i*stride),B.readFloatLE(off+i*stride+4)]);});
 const all=arrays.flat(),floor=(i:number)=>Math.floor(Math.min(...all.map(p=>p[i]))*16)/16-.0625,ceil=(i:number)=>Math.ceil(Math.max(...all.map(p=>p[i]))*16)/16+.0625;
 const box=[floor(0),floor(1),ceil(0),ceil(1)],parts=[B];let n=B.length;const append=(data:Buffer,target?:number)=>{const k=(4-n%4)%4;if(k)parts.push(Buffer.alloc(k));n+=k;const id=G.bufferViews.length;G.bufferViews.push({buffer:0,byteOffset:n,byteLength:data.length,...(target?{target}:{})});parts.push(data);n+=data.length;return id;};
 const image=(G.images??=[]).push({name:slot?'Rooted cartilage pigment':'Stationary optical pigment',bufferView:append(paintPNG(size,box,paint)),mimeType:'image/png'})-1;
 const sampler=(G.samplers??=[]).push({magFilter:9729,minFilter:9987,wrapS:33071,wrapT:33071})-1;
 const tex=(G.textures??=[]).push({source:image,sampler})-1;
 for(let k=0;k<picks.length;k++){const p=picks[k],uv=arrays[k],data=Buffer.alloc(uv.length*8);
 uv.forEach(([x,y],i)=>{data.writeFloatLE((x-box[0])/(box[2]-box[0]),i*8);data.writeFloatLE((box[3]-y)/(box[3]-box[1]),i*8+4);});
 const id=G.accessors.length;G.accessors.push({bufferView:append(data,34962),componentType:5126,count:uv.length,type:'VEC2'});
 if(slot===0&&p.attributes.TEXCOORD_1!==undefined)throw Error('Original author chart would overwrite TEXCOORD_1');
 if(slot===0){p.attributes.TEXCOORD_1=p.attributes.TEXCOORD_0;p.attributes.TEXCOORD_0=id;delete p.attributes.COLOR_0;}else{p.attributes.TEXCOORD_1=id;}
 const m=JSON.parse(JSON.stringify(G.materials[p.material]));m.name=slot?'Skin with rooted cartilage pigment':'Corneal pigment';m.pbrMetallicRoughness.baseColorFactor=[1,1,1,1];m.pbrMetallicRoughness.baseColorTexture={index:tex,texCoord:slot};p.material=G.materials.push(m)-1;}
 G.buffers[0].byteLength=n;const js=Buffer.from(JSON.stringify(G));const jp=(4-js.length%4)%4,bp=(4-n%4)%4,total=28+js.length+jp+n+bp,header=Buffer.alloc(20),bh=Buffer.alloc(8);
 header.write('glTF');header.writeUInt32LE(2,4);header.writeUInt32LE(total,8);header.writeUInt32LE(js.length+jp,12);header.write('JSON',16);bh.writeUInt32LE(n+bp);bh.write('BIN',4);
 return Buffer.concat([header,js,Buffer.alloc(jp,32),bh,...parts,Buffer.alloc(bp)]);
}
