// Deterministic audit geometry byte protocol. Every rendered physical hair
// mesh and the actual semantic head contribute the name, Float32 XYZ and
// normalized Uint32 triangle indices. A standard browser can independently
// hash precisely the same data as the local audit without source pixels.
export function renderGeometryBytes(head,records){
 const all=[{name:'HEAD',mesh:head},...records],encoder=new TextEncoder(),chunks=[];
 for(const {name,mesh} of all){
  const g=mesh.geometry,a=encoder.encode(name),p=g.attributes.position.array,I=g.index?.array;
  if(!I||p.length%3||I.length%3)throw Error('Expected indexed actual triangle geometry');
  const header=new Uint8Array(12),dh=new DataView(header.buffer);
  [a.length,p.length,I.length].forEach((v,i)=>dh.setUint32(4*i,v,true));
  const data=new Uint8Array(4*(p.length+I.length)),dv=new DataView(data.buffer);
  for(let i=0;i<p.length;i++)dv.setFloat32(4*i,p[i],true);
  for(let i=0;i<I.length;i++)dv.setUint32(4*(p.length+i),I[i],true);
  chunks.push(header,a,data)
 }
 const out=new Uint8Array(chunks.reduce((s,a)=>s+a.length,0));let offset=0;
 for(const a of chunks){out.set(a,offset);offset+=a.length}
 return out
}
