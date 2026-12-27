/** Version 1 of the exact ordered indexed-geometry receipt protocol.
 * Records are explicit names, flat XYZ coordinates, flat triangle indices.
 * No mesh traversal, transform, material, view, skin or morph evaluation
 * occurs here: callers must pass the actual rendered geometry in the stated
 * coordinate space. Float32/Uint32 little endian matches ordinary glTF data. */
export function geometryReceiptBytes(records) {
  if (!Array.isArray(records) || !records.length) throw new Error('Expected a nonempty ordered geometry record list');
  const encoder = new TextEncoder(), decoder = new TextDecoder('utf-8', {fatal:true,ignoreBOM:true}), seen = new Set(), chunks = [];
  let total = 0;
  const arrayLike = x => Array.isArray(x) || ArrayBuffer.isView(x) && !(x instanceof DataView);
  for (const record of records) {
    if (!record || typeof record.name !== 'string' || !record.name.length || seen.has(record.name)) throw new Error('Expected unique nonempty mesh names');
    const name = encoder.encode(record.name);
    if (decoder.decode(name) !== record.name) throw new Error('Expected well-formed UTF-8 mesh name');
    seen.add(record.name);
    const p = record.positions, f = record.indices;
    if (!arrayLike(p) || !arrayLike(f) || !p.length || !f.length || p.length % 3 || f.length % 3) throw new Error('Expected nonempty flat XYZ and triangle-index arrays');
    if (Math.max(name.length,p.length,f.length) > 0xffffffff) throw new Error('Receipt field exceeds Uint32 length');
    const size = 12 + name.length + 4 * (p.length + f.length);
    total += size;
    if (!Number.isSafeInteger(total) || total > 0xffffffff) throw new Error('Receipt exceeds supported byte length');
    const chunk = new Uint8Array(size), view = new DataView(chunk.buffer), offset = 12 + name.length;
    [name.length,p.length,f.length].forEach((n,i)=>view.setUint32(i*4,n,true));chunk.set(name,12);
    for (let i=0;i<p.length;i++) {
      const v = p[i];
      if(typeof v !== 'number' || !Number.isFinite(v) || !Number.isFinite(Math.fround(v))) throw new Error('Expected finite Float32 position coordinates');
      view.setFloat32(offset+4*i,v,true);
    }
    for (let i=0;i<f.length;i++) {
      const v=f[i];
      if(!Number.isInteger(v) || v<0 || v>=p.length/3 || v>0xffffffff) throw new Error('Expected unsigned in-range triangle indices');
      view.setUint32(offset+4*(p.length+i),v,true);
    }
    chunks.push(chunk);
  }
  const out = new Uint8Array(total);
  let offset = 0;
  for (const chunk of chunks) {out.set(chunk,offset);offset+=chunk.length;}
  return out;
}
/** A geometry-only receipt. The caller must compare the coordinate-space,
 * capture context, source/version and artifact hashes independently. */
export async function geometryReceipt(records) {
  const data=geometryReceiptBytes(records);
  const digest=new Uint8Array(await globalThis.crypto.subtle.digest('SHA-256',data));
  return {protocol:'indexed-geometry-le-v1',meshCount:records.length,bytes:data.length,sha256:Array.from(digest,n=>n.toString(16).padStart(2,'0')).join('')};
}

/** Compare independently generated receipts before drawing or saving pixels. */
export function verifyGeometryReceipt(expected,actual){
  const valid=r=>r&&r.protocol==='indexed-geometry-le-v1'&&Number.isSafeInteger(r.meshCount)&&r.meshCount>0&&Number.isSafeInteger(r.bytes)&&r.bytes>=37&&r.bytes<=0xffffffff&&r.meshCount<=Math.floor(r.bytes/37)&&typeof r.sha256==='string'&&/^[0-9a-f]{64}$/.test(r.sha256);
  if(!valid(expected)||!valid(actual)||['protocol','meshCount','bytes','sha256'].some(k=>expected[k]!==actual[k]))throw new Error('Rendered geometry receipt mismatch');
}
