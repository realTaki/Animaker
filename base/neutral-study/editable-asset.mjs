// Numeric authoring data, not a renderer or a model generator. A sparse
// Float64 numeric delta over exact Float32/64 source values reproduces known
// authored endpoints bit for bit; the original stored glTF relative deltas
// are a distinct array and can be packed directly without round-trip loss.
const typed={f32:Float32Array,f64:Float64Array,u16:Uint16Array,u32:Uint32Array,u8:Uint8Array};
const get={f32:'getFloat32',f64:'getFloat64',u16:'getUint16',u32:'getUint32',u8:'getUint8'};
const set={f32:'setFloat32',f64:'setFloat64',u16:'setUint16',u32:'setUint32',u8:'setUint8'};
const alphabet='ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/';
const kind=a=>Object.keys(typed).find(k=>a instanceof typed[k]);
function finite(a){for(let i=0;i<a.length;i++)if(!Number.isFinite(a[i]))return false;return true;}
function dense(a,min=0){if(!Array.isArray(a)||a.length<min)return false;for(let i=0;i<a.length;i++)if(!Object.hasOwn(a,i))return false;return true;}
function safeCount(n){return Number.isSafeInteger(n)&&n>=0;}
function checkedRecord(r,{maximumCount=Number.MAX_SAFE_INTEGER,expectedKind=null,exactCount=null}={}){
 if(!r||typeof r!=='object'||!Object.hasOwn(r,'kind')||!Object.hasOwn(r,'count')||!Object.hasOwn(r,'leBase64')||typeof r.kind!=='string'||!Object.hasOwn(typed,r.kind)||!safeCount(r.count)||!safeCount(maximumCount)||r.count>maximumCount||(expectedKind!==null&&r.kind!==expectedKind)||(exactCount!==null&&r.count!==exactCount)||typeof r.leBase64!=='string')throw Error('Malformed or oversized authoring array header');
 const A=typed[r.kind],bytes=r.count*A.BYTES_PER_ELEMENT,n=4*Math.ceil(bytes/3),s=r.leBase64;
 if(!safeCount(bytes)||!safeCount(n)||s.length!==n)throw Error('Authoring numeric encoded byte length mismatch');
 const pad=(3-bytes%3)%3,payload=s.length-pad;
 // Require canonical RFC4648 base64, including zero unused pad bits. Do
 // not decode a giant/malformed string before header and length checks.
 for(let i=0;i<payload;i++)if(alphabet.indexOf(s[i])<0)throw Error('Noncanonical authoring base64');
 for(let i=payload;i<s.length;i++)if(s[i]!=='=')throw Error('Noncanonical authoring base64 padding');
 if(pad&&alphabet.indexOf(s[payload-1])%(pad===2?16:4)!==0)throw Error('Noncanonical authoring base64 pad bits');
 return {r,A,bytes};
}
function decodeChecked({r,A,bytes}){
 const raw=Uint8Array.from(atob(r.leBase64),c=>c.charCodeAt(0));if(raw.byteLength!==bytes)throw Error('Authoring numeric decoded byte length mismatch');
 const dv=new DataView(raw.buffer),a=new A(r.count);for(let i=0;i<a.length;i++)a[i]=dv[get[r.kind]](i*A.BYTES_PER_ELEMENT,true);if(!finite(a))throw Error('Nonfinite authored numeric array');return a;
}
export function packArray(a){
 const k=kind(a);if(!k||!finite(a))throw Error('Expected finite typed authoring array');const bytes=a.length*a.BYTES_PER_ELEMENT;if(!safeCount(bytes))throw Error('Authoring numeric array too large');
 const dv=new DataView(new ArrayBuffer(bytes));for(let i=0;i<a.length;i++)dv[set[k]](i*a.BYTES_PER_ELEMENT,a[i],true);const b=new Uint8Array(dv.buffer);let s='';for(let i=0;i<b.length;i+=8192)s+=String.fromCharCode(...b.subarray(i,i+8192));return {kind:k,count:a.length,leBase64:btoa(s)};
}
export function unpackArray(r,{maximumCount=Number.MAX_SAFE_INTEGER}={}){return decodeChecked(checkedRecord(r,{maximumCount}));}
export function sparseExactDelta(a,b){
 if(kind(a)!==kind(b)||!(a instanceof Float32Array||a instanceof Float64Array)||a.length!==b.length||a.length>0x100000000||!finite(a)||!finite(b))throw Error('Incompatible floating authored endpoint');
 const ix=[],d=[],nz=[],repair=[],rv=[];for(let i=0;i<a.length;i++){
  if(Object.is(a[i],b[i]))continue;const q=b[i]-a[i];if(!Number.isFinite(q))throw Error('Authored numeric difference overflow');ix.push(i);d.push(q);
  if(Object.is(b[i],-0)){nz.push(i);continue;}
  const x=a instanceof Float32Array?Math.fround(a[i]+q):a[i]+q;if(!Object.is(x,b[i])){repair.push(i);rv.push(b[i]);}
 }
 const r={indices:packArray(Uint32Array.from(ix)),delta:packArray(Float64Array.from(d)),negativeZero:packArray(Uint32Array.from(nz)),exactRepairIndices:packArray(Uint32Array.from(repair)),exactRepairValues:packArray(a.constructor.from(rv))};
 const v=applySparseDelta(a,r);for(let i=0;i<v.length;i++)if(!Object.is(v[i],b[i]))throw Error('Exact sparse numeric endpoint not representable');return r;
}
function validateIndices(ix,count){let last=-1;for(const i of ix){if(i<=last||i>=count)throw Error('Invalid authored sparse slot');last=i;}}
// Monotonic two-pointer subset proof; never an O(n²) includes scan over
// large positional or normal-repair arrays.
function subsetLocations(sub,ix){const pos=new Uint32Array(sub.length);let j=0;for(let k=0;k<sub.length;k++){while(j<ix.length&&ix[j]<sub[k])j++;if(j>=ix.length||ix[j]!==sub[k])throw Error('Invalid exceptional authored slot');pos[k]=j;}return pos;}
export function applySparseDelta(a,r,weight=1){
 if(!(a instanceof Float32Array||a instanceof Float64Array)||!finite(a)||!Number.isFinite(weight)||weight<0||weight>1||a.length>0x100000000||!r||typeof r!=='object'||!['indices','delta','negativeZero','exactRepairIndices','exactRepairValues'].every(k=>Object.hasOwn(r,k)))throw Error('Invalid authored numeric base/weight or record');
 // Validate ALL record headers and count bounds before allocating or
 // decoding any sparse stream. Exceptional slots are subsets of changed.
 const h=checkedRecord(r.indices,{expectedKind:'u32',maximumCount:a.length}),n=h.r.count;
 const d0=checkedRecord(r.delta,{expectedKind:'f64',maximumCount:n,exactCount:n});
 const z0=checkedRecord(r.negativeZero,{expectedKind:'u32',maximumCount:n});
 const i0=checkedRecord(r.exactRepairIndices,{expectedKind:'u32',maximumCount:n});
 const v0=checkedRecord(r.exactRepairValues,{expectedKind:kind(a),maximumCount:n,exactCount:i0.r.count});
 const ix=decodeChecked(h),d=decodeChecked(d0),nz=decodeChecked(z0),ri=decodeChecked(i0),rv=decodeChecked(v0);validateIndices(ix,a.length);validateIndices(nz,a.length);validateIndices(ri,a.length);
 const zl=subsetLocations(nz,ix),rl=subsetLocations(ri,ix);let j=0;for(let k=0;k<ri.length;k++){while(j<nz.length&&nz[j]<ri[k])j++;if(j<nz.length&&nz[j]===ri[k])throw Error('Conflicting authored exceptional slots');}
 // Check exceptional values represent the numeric delta they claim, not
 // arbitrary unchecked replacements. Finite normal records still represent
 // the provided delta; the caller authenticates the actual baseline.
 for(let k=0;k<nz.length;k++)if(!Object.is(d[zl[k]],-0-a[nz[k]]))throw Error('Inconsistent signed-zero delta');
 for(let k=0;k<ri.length;k++){const i=ri[k],q=d[rl[k]],x=a instanceof Float32Array?Math.fround(a[i]+q):a[i]+q;if(Object.is(x,rv[k])||Object.is(rv[k],-0)||!Object.is(q,rv[k]-a[i]))throw Error('Inconsistent exact authored endpoint repair');}
 const v=a.slice();if(weight!==0)for(let j=0;j<ix.length;j++)v[ix[j]]+=weight*d[j];if(weight===1){for(const i of nz)v[i]=-0;for(let j=0;j<ri.length;j++)v[ri[j]]=rv[j];}if(!finite(v))throw Error('Nonfinite authored endpoint');return v;
}
/** Dense nonempty shape and ID sanity only, not a manifold, degeneracy or
 * intersection certificate. Subsequent explicit topology/geometry gates
 * validate real connected shape, winding, areas, local/global clearance. */
export function validateAssetTopology(m){
 const {vertices,faces,labels}=m??{};
 if(!dense(vertices,3)||!dense(faces,1)||!dense(labels,3)||vertices.length!==labels.length)throw Error('Invalid dense nonempty stable authoring topology');
 const ids=new Set();for(let i=0;i<vertices.length;i++){const p=vertices[i],label=labels[i];if(!dense(p,3)||p.length!==3||p.some(x=>!Number.isFinite(x))||typeof label!=='string'||!label||ids.has(label))throw Error('Invalid stable authoring coordinate or ID');ids.add(label);}
 for(const f of faces){if(!dense(f,3))throw Error('Invalid dense authoring polygon');const indices=new Set();for(const i of f){if(!Number.isSafeInteger(i)||i<0||i>=vertices.length||indices.has(i))throw Error('Invalid authoring face index');indices.add(i);}}
 return {vertices:vertices.length,faces:faces.length};
}
