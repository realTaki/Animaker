// Convert an indexed open curved surface into a genuine closed 3D volume.
// Weld collapsed surface poles, orient front consistently, cap recessed
// opposite surface and join the entire boundary with side quads.
export function closeSurfaceVolume(vertices,faces,{axis=2,depth=.04}={}){
 if(!(depth>0))throw Error('Positive depth required');
 const compact=[],map=new Map(),remap=vertices.map(p=>{const k=p.map(x=>Math.round(x*1e7)).join(':');if(!map.has(k)){map.set(k,compact.length);compact.push(p.slice())}return map.get(k)});
 let f=faces.map(t=>t.map(i=>remap[i])).filter(t=>new Set(t).size===t.length);
 // Face front should point toward +axis; use signed dominant normal sum.
 const unit=(a,b,c)=>{let u=b.map((x,i)=>x-a[i]),v=c.map((x,i)=>x-a[i]);return [u[1]*v[2]-u[2]*v[1],u[2]*v[0]-u[0]*v[2],u[0]*v[1]-u[1]*v[0]]};
 let normal=f.reduce((n,t)=>n+unit(...t.slice(0,3).map(i=>compact[i]))[axis],0);if(normal<0)f=f.map(t=>t.slice().reverse());
 let E=new Map();for(const t of f)for(let i=0;i<t.length;i++){const a=t[i],b=t[(i+1)%t.length],k=a<b?a+':'+b:b+':'+a;if(!E.has(k))E.set(k,[]);E.get(k).push([a,b])}
 let N=compact.length,back=compact.map(p=>p.map((x,i)=>i===axis?x-depth:x)),all=[...f,...f.map(t=>t.map(i=>i+N).reverse())];
 for(const e of E.values()){if(e.length===1){const [a,b]=e[0];all.push([b,a,a+N,b+N])}else if(e.length!==2)throw Error('Cannot close nonmanifold surface')}
 return {vertices:[...compact,...back],faces:all};
}
