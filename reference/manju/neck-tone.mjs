import * as T from 'three';
// Fixed camera-independent baked visibility of upper head against
// four fixed world/anatomical directions of one stylized light.
const sat=x=>Math.max(0,Math.min(1,x)),s=x=>{x=sat(x);return x*x*(3-2*x)};
const LIGHT_DIRECTIONS=Object.freeze([[.92,1,.52],[.72,1,.52],[1.08,1,.52],[.92,1,.36]].map(Object.freeze));
const cache=[];
export function neckToneSupport(p){
 const {y,z}=p;return s((.108-y)/.044)*s((.260-z)/.075)*s((y+.365)/.11)*s((z+.18)/.075);
}
export function applyNeckTone(root,mode='short',shadowGeometry=null){
 const variant=['long','medium','short'].indexOf(mode);
 if(variant<0)throw Error('Unknown fixed neck tone');

 const head=root.children.find(x=>x.name==='head');const g=head.geometry,p=g.attributes.position,N=g.attributes.normal,c=g.attributes.color,Q=shadowGeometry??g,q=Q.attributes.position,Qn=Q.attributes.normal;
 if(!p||!N||!c||!q||!Qn||!Q.index||!g.index||q.count!==p.count||Q.index.count!==g.index.count)throw Error('Fixed neutral shadow correspondence invalid');
 if(!Q.index.array.every((x,i)=>x===g.index.array[i]))throw Error('Fixed neutral shadow topology mismatch');
 const M=new T.Mesh(Q,new T.MeshBasicMaterial({side:T.DoubleSide}));M.updateMatrixWorld(true);
 const ray=new T.Raycaster();ray.near=.003;ray.far=.9;let data=[];
 const directions=LIGHT_DIRECTIONS.map(x=>new T.Vector3(...x).normalize()),dark=new T.Color(0xd59084),light=new T.Color(0xf7c5b5);
 const v=new T.Vector3(),n=new T.Vector3(),color=new T.Color(),base=new T.Color();let changed=0,shade=0;
 const cached=cache.find(r=>r.positions.length===q.array.length&&r.positions.every((x,i)=>x===q.array[i])&&r.indices.length===Q.index.array.length&&r.indices.every((x,i)=>x===Q.index.array[i])&&r.normals.length===Qn.array.length&&r.normals.every((x,i)=>x===Qn.array[i]));let raw=cached?.raw;
 if(!raw){
  raw=new Float32Array(q.count);
  for(let i=0;i<q.count;i++){
   v.fromBufferAttribute(q,i);n.fromBufferAttribute(Qn,i).normalize();const w=s((.108-v.y)/.044)*s((.260-v.z)/.075)*s((v.y+.365)/.11);
   if(w===0)continue;
   for(const L of directions){ray.set(v.clone().addScaledVector(n,.0015),L);const hit=ray.intersectObject(M,false);if(hit.some(x=>x.distance>.008))raw[i]+=1/directions.length;}
  }
  // Smooth the fixed occlusion weight over the actual existing connected
  // vertex adjacency to avoid a tiny triangulated shadow staircase.
  const adj=Array.from({length:q.count},()=>new Set()),ix=Q.index.array;
  for(let i=0;i<ix.length;i+=3){const a=ix[i],b=ix[i+1],c=ix[i+2];adj[a].add(b).add(c);adj[b].add(a).add(c);adj[c].add(a).add(b)}
  for(let j=0;j<2;j++){const next=raw.slice();for(let i=0;i<raw.length;i++){if(!adj[i].size)continue;let avg=0;for(const n of adj[i])avg+=raw[n]/adj[i].size;next[i]=.55*raw[i]+.45*avg}raw=next}
  cache.push({positions:q.array.slice(),indices:Q.index.array.slice(),normals:Qn.array.slice(),raw});if(cache.length>4)cache.shift();
 }
 const [start,rise]=[[.23,.13],[.18,.12],[.15,.095]][variant];
 for(let i=0;i<p.count;i++){
  v.fromBufferAttribute(p,i);n.fromBufferAttribute(N,i).normalize();
  // Upper/lower actual neck surface only; leave the lower face, eyes,
  // lips, ears and posterior cranium beyond support entirely unchanged.
  const w=s((.108-v.y)/.044)*s((.260-v.z)/.075)*s((v.y+.365)/.11);
  if(w===0){data.push([i,0,0]);continue}
  const shadow=raw[i];let d=s((shadow-.15)/.63)*s((v.y+start)/rise);base.fromBufferAttribute(c,i);
  color.copy(light).lerp(dark,d);
  // Transition toward existing color at the front chin, low neckline and
  // untested posterior skin, avoiding arbitrary light stripes.
  const protect=s((v.z+.18)/.075),blend=w*protect*.82;
  if(blend>0){base.lerp(color,blend);c.setXYZ(i,base.r,base.g,base.b);changed++;if(shadow>=.5)shade++}
  data.push([i,shadow,blend])
 }
 c.needsUpdate=true;M.material.dispose();return {changed,shade,data}
}
