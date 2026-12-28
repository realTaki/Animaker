/** Minimal standard GLB buffer reader/writer. All unrelated buffer bytes and
 * their accessors remain unchanged. A second chart does not replace the
 * role's original drawing data. Only uncompressed embedded primitives. */
export function readDoc(data:Buffer){
 if(data.length<28||data.toString('ascii',0,4)!=='glTF'||data.readUInt32LE(4)!==2||data.readUInt32LE(8)!==data.length||data.toString('ascii',16,20)!=='JSON')throw Error("Expected GLB v2");
 const j=data.readUInt32LE(12);
 if(j%4!==0||28+j>data.length||data.toString('ascii',24+j,27+j)!=='BIN'||data.readUInt32LE(20+j)!==data.length-28-j)throw Error("Invalid embedded chunks");
 const g=JSON.parse(data.subarray(20,20+j).toString()),b=data.subarray(28+j,28+j+g.buffers[0].byteLength);
 if(g.buffers.length!==1||g.buffers[0].uri||g.buffers[0].byteLength!==b.length)throw Error("Expected embedded GLB");
 function values(i:number){const a=g.accessors[i],v=g.bufferViews[a.bufferView];const dim=({SCALAR:1,VEC2:2,VEC3:3,VEC4:4} as any)[a.type];const bytes=({5121:1,5123:2,5125:4,5126:4}as any)[a.componentType];if(!dim||!bytes||a.sparse||v.buffer!==0||a.normalized)throw Error("Unsupported ribbon attribute");
  const n=a.count,buf=new Float64Array(n*dim),base=(v.byteOffset??0)+(a.byteOffset??0),stride=v.byteStride??bytes*dim;
  for(let j=0;j<n;j++)for(let k=0;k<dim;k++){const at=base+stride*j+k*bytes;buf[j*dim+k]=a.componentType===5126?b.readFloatLE(at):bytes===4?b.readUInt32LE(at):bytes===2?b.readUInt16LE(at):b.readUInt8(at);}
  return buf;}
 return {g,b,values};
}
export function addRibbonMap(data:Buffer,primitive:(g:any)=>any,uv:Float32Array,png:Buffer,label:string){
 const {g,b,values}=readDoc(data),p=primitive(g),orig=g.materials[p.material];
 if(orig.alphaMode&&orig.alphaMode!=='OPAQUE')throw Error("Translucent source is not a solid substitute");
 if(!png.subarray(0,8).equals(Buffer.from([137,80,78,71,13,10,26,10])))throw Error("Expected PNG pigment");
 if(uv.some(q=>!Number.isFinite(q)||q<0||q>1))throw Error("Invalid ribbon coordinates");
 if(p.attributes.COLOR_0!==undefined){
   const id=p.attributes.COLOR_0,a=g.accessors[id],w=a.type==='VEC4'?4:a.type==='VEC3'?3:0,v=values(id);
   if(!w||v.some((x,i)=>!Number.isFinite(x)||x!==v[i%w]))throw Error("Refusing to replace an artist's non-uniform vertex paint");
   if(w===4&&v[3]!==1)throw Error("Refusing to replace source alpha");
 }
 if(p.attributes.TEXCOORD_1!==undefined||orig.pbrMetallicRoughness?.baseColorTexture||g.accessors[p.attributes.POSITION].count!==uv.length/2)throw Error("No unused material/coordinate slot");
 const parts=[b];let length=b.length;
 const append=(data:Buffer,target?:number)=>{const pad=(4-length%4)%4;parts.push(Buffer.alloc(pad),data);length+=pad;
 const i=g.bufferViews.push({buffer:0,byteOffset:length,byteLength:data.length,...(target?{target}:{})})-1;length+=data.length;return i;};
 const raw=Buffer.from(uv.buffer,uv.byteOffset,uv.byteLength),av=append(raw,34962);p.attributes.TEXCOORD_1=g.accessors.push({bufferView:av,componentType:5126,type:"VEC2",count:uv.length/2})-1;
 // Replace the now-redundant solid vertex tint with the actual base colour
 // texture. Original data are retained in the buffer and source scene.
 delete p.attributes.COLOR_0;
 const image=(g.images??=[]).push({name:label,mimeType:"image/png",bufferView:append(png)})-1;const sampler=(g.samplers??=[]).push({magFilter:9729,minFilter:9987,wrapS:33071,wrapT:33071})-1;
 const tex=(g.textures??=[]).push({sampler,source:image})-1,m=structuredClone(orig);m.name=label;m.pbrMetallicRoughness.baseColorFactor=[1,1,1,1];m.pbrMetallicRoughness.baseColorTexture={index:tex,texCoord:1};p.material=g.materials.push(m)-1;
 g.buffers[0].byteLength=length;const j=Buffer.from(JSON.stringify(g)),jp=(4-j.length%4)%4,bp=(4-length%4)%4,h=Buffer.alloc(20),v=Buffer.alloc(8);
 h.write('glTF');h.writeUInt32LE(2,4);h.writeUInt32LE(28+j.length+jp+length+bp,8);h.writeUInt32LE(j.length+jp,12);h.write('JSON',16);v.writeUInt32LE(length+bp);v.write('BIN',4);return Buffer.concat([h,j,Buffer.alloc(jp,32),v,...parts,Buffer.alloc(bp)]);
}
