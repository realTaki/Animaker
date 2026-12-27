import data from './front-lock-distal-section-edits.json' with {type:'json'};
// Canonical role-owned direct section edit. Baseline roots and topology stay
// untouched. The fixed anatomical translations derive from physical collar
// and layer surface depth, not the viewer. The small curls also taper without
// lengthening the original curve. This is a neutral mesh edit, not a dynamic
// collision guarantee.
export function fixedMeshFingerprint(values,kind){
 const b=new ArrayBuffer(4),v=new DataView(b);let h=0xcbf29ce484222325n;for(const x of values){if(kind==='f32')v.setFloat32(0,x,true);else v.setUint32(0,x,true);for(let j=0;j<4;j++)h=((h^BigInt(v.getUint8(j)))*0x100000001b3n)&0xffffffffffffffffn}return h.toString(16).padStart(16,'0');
}
export function refineFrontLockShape(d,name){
 const q=data.sectionEdits[name];if(!q)return d.vertices;
 const N=d.around,R=d.stations+1,V=d.vertices;if(N!==12||!(R===37||R===40)||V.length!==R*N+2||q.x.length!==R||q.width.length!==R||q.z.length!==R)throw Error('Front lock topology changed');
 if(data.schema!=='fixed-section-edit-v1'||!q.x.every(x=>Number.isFinite(x)&&Math.abs(x)<=.13)||!q.z.every(x=>Number.isFinite(x)&&x>=0&&x<=.13)||!q.width.every(x=>Number.isFinite(x)&&x>=.70&&x<=1))throw Error('Invalid fixed section edit');
 if(fixedMeshFingerprint(V.flat(),'f32')!==q.baselinePositionFNV64||fixedMeshFingerprint(d.indices,'u32')!==q.baselineIndexFNV64)throw Error('Front lock edit requires its frozen baseline P/I; re-audit before reuse');
 const C=[];for(let j=0;j<R;j++)C.push(V.slice(j*N,(j+1)*N).reduce((s,p)=>s+Math.fround(p[0]),0)/N);
 return V.map((p,i)=>{const j=i===V.length-2?0:i===V.length-1?R-1:Math.floor(i/N),x=q.x[j],z=q.z[j],w=q.width[j];if(!x&&!z&&w===1)return p;
 const px=Math.fround(p[0]),pz=Math.fround(p[2]);return [(i>=V.length-2?px:C[j]+(px-C[j])*w)+x,p[1],pz+z]});
}
