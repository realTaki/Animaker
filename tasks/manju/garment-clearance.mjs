import {projectedSampler} from '../../base/neutral-study/projected-anchor.mjs';
// Role-owned named physical cloth surfaces, not ink outlines, and not
// inferred from the camera. Keep real garment contact data independently.
const primary=/^(fitted sailor bodice|set-in sleeve (-1|1)|sailor shoulder underlay|folded sailor yoke|back sailor flap|inner bib|burgundy neckerchief fold|scarf knot|tied scarf falling panel)$/;
export function physicalGarmentSurfaces(root){
 if(!root)throw Error('Actual garment root is required');
 root.updateMatrixWorld(true);const meshes=[],seen=new Map();
 root.traverse(o=>{
  const name=o.userData?.semanticName||o.name;
  if(!o.isMesh||!primary.test(name)||!o.geometry?.index)return;
  const i=seen.get(name)||0;seen.set(name,i+1);
  const g=o.geometry.clone().applyMatrix4(o.matrixWorld);
  meshes.push({name:name+'#'+i,geometry:g})
 });
 if(meshes.length<9)throw Error('Missing real garment surfaces');
 return meshes;
}
export function garmentBackSampler(root,headBack){
 const parts=physicalGarmentSurfaces(root);
 const samplers=parts.map(({geometry:g})=>{const fn=projectedSampler(g,[0,1,2],-1);g.dispose();return fn});
 return (x,y)=>{
  let z=headBack?.(x,y)??null;
  for(const sample of samplers){const b=sample(x,y);if(b!==null&&(z===null||b<z))z=b}
  return z;
 };
}

// Role experiment: existing baseline contacts are not merely grandfathered.
// Shift each actual distal ribbon cross-section away from the sampled
// back cloth surface, leaving scalp/ear/upper head attachments alone.
// This is a real geometric translation of the full local oval, not alpha,
// a screen-space hair patch, or an attempt to erase measured contact.
const sat=x=>Math.max(0,Math.min(1,x)),smooth=x=>{x=sat(x);return x*x*(3-2*x)};
export function separateContactingTail(data,cloth){
 const N=data.around,R=data.stations+1,V=data.vertices;
 if(!cloth||V.length!==R*N+2)throw Error('Expected connected ribbon sections and actual garment surface');
 const needs=[],ys=[];
 for(let j=0;j<R;j++){
  const ps=V.slice(j*N,(j+1)*N),y=ps.reduce((a,p)=>a+p[1]/N,0);ys.push(y);
  let need=0;
  for(const p of ps){if(p[2]>.10||p[1]>.13)continue;const z=cloth(p[0],p[1]);if(z!==null)need=Math.max(need,p[2]-z+.012)}
  needs.push(Math.max(0,need)*smooth((.17-y)/.24));
 }
 const offsets=needs.map((v,j)=>Math.max(v,.9*(needs[j-1]||0),.9*(needs[j+1]||0),.60*(needs[j-2]||0),.60*(needs[j+2]||0),.35*(needs[j-3]||0),.35*(needs[j+3]||0),.15*(needs[j-4]||0),.15*(needs[j+4]||0))*smooth((.20-ys[j])/.16));
 return {vertices:V.map((p,k)=>{const j=k===V.length-2?0:k===V.length-1?R-1:Math.floor(k/N);return [p[0],p[1],p[2]-offsets[j]]}),maximumH:Math.max(...offsets),sections:offsets.filter(x=>x>1e-7).length}
}
