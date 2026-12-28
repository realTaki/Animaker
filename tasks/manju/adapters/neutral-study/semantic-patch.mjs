// Replace an arbitrary contiguous topological disk of quad faces with an
// explicit annulus or bowl. Boundary orientation is inherited from removed
// faces. Role callbacks specify 3D ring vertices, never camera parameterization.
const edge=(a,b)=>a<b?a+':'+b:b+':'+a;
export function diskBoundary(faces,faceIds){
 const count=new Map(),direct=new Map();
 for(const j of faceIds){const f=faces[j];if(!f)throw Error('Unknown patch face');
  for(let i=0;i<f.length;i++){
   const a=f[i],b=f[(i+1)%f.length],k=edge(a,b);count.set(k,(count.get(k)||0)+1);direct.set(k,[a,b]);
  }
 }
 const next=new Map(),prev=new Map();for(const [k,n] of count){if(n===1){const [a,b]=direct.get(k);if(next.has(a)||prev.has(b))throw Error('Patch boundary branches');next.set(a,b);prev.set(b,a)}else if(n!==2)throw Error('Nonmanifold patch')}
 if(!next.size)throw Error('Patch has no boundary');
 const start=next.keys().next().value,loop=[start];let v=next.get(start);
 while(v!==start){if(!next.has(v)||loop.includes(v)||loop.length>next.size)throw Error('Patch boundary is not a cycle');loop.push(v);v=next.get(v)}
 if(loop.length!==next.size)throw Error('Patch must have exactly one boundary');
 return loop;
}
export function insertRingPatch(mesh,faceIds,label,rings,{cap=null}={}){
 const remove=new Set(faceIds),outer=diskBoundary(mesh.faces,[...remove]),vertices=mesh.vertices.map(v=>v.slice()),labels=mesh.labels.slice();
 const boundary=outer.map(i=>vertices[i]),loops=[outer],faces=mesh.faces.filter((_,i)=>!remove.has(i)),newIds=[];
 const ringCoordinates=rings(boundary);
 for(const [j,ps] of ringCoordinates.entries()){
  if(ps.length!==outer.length||ps.some(p=>p.length!==3||p.some(x=>!Number.isFinite(x))))throw Error('Invalid patch ring');
  const loop=[];for(const [k,p] of ps.entries()){loop.push(vertices.length);vertices.push(p);labels.push(label+'/ring'+j+'/'+k)}
  const prev=loops.at(-1);for(let k=0;k<loop.length;k++){let n=(k+1)%loop.length;newIds.push(faces.length);faces.push([prev[k],prev[n],loop[n],loop[k]])}
  loops.push(loop);
 }
 if(cap){const i=vertices.length;vertices.push(cap);labels.push(label+'/cap');const L=loops.at(-1);for(let k=0;k<L.length;k++){newIds.push(faces.length);faces.push([L[k],L[(k+1)%L.length],i])}}
 return {vertices,faces,labels,loops,patchFaceIds:newIds};
}
export function compactMesh(mesh){
 const active=[...new Set(mesh.faces.flat())].sort((a,b)=>a-b),remap=new Map(active.map((v,i)=>[v,i]));
 return {vertices:active.map(i=>mesh.vertices[i]),faces:mesh.faces.map(f=>f.map(i=>remap.get(i))),labels:active.map(i=>mesh.labels[i])};
}
// Same deterministic edge-insertion and face order as subdivideMesh.
export function subdivisionLabels(mesh){
 const out=mesh.labels.map(s=>'v/'+s),edges=new Map();for(const f of mesh.faces)for(let i=0;i<f.length;i++){
  const x=mesh.labels[f[i]],y=mesh.labels[f[(i+1)%f.length]],k=x<y?x+'|'+y:y+'|'+x;
  if(!edges.has(k))edges.set(k,out.length),out.push('e/'+k);
 }
 for(const f of mesh.faces)out.push('f/'+f.map(i=>mesh.labels[i]).sort().join('|'));
 return out;
}
export function topologyReport(mesh){
 const E=new Map(),adj=mesh.vertices.map(()=>new Set()),used=new Set();
 for(const f of mesh.faces){
  if(f.length<3||new Set(f).size!==f.length)throw Error('Degenerate polygon');
  for(let i=0;i<f.length;i++){const a=f[i],b=f[(i+1)%f.length],k=edge(a,b);used.add(a);used.add(b);adj[a].add(b);adj[b].add(a);if(!E.has(k))E.set(k,[]);E.get(k).push([a,b]);}
 }
 const unseen=new Set(used);let components=0;while(unseen.size){components++;let q=[unseen.values().next().value];unseen.delete(q[0]);while(q.length)for(const b of adj[q.pop()])if(unseen.delete(b))q.push(b)}
 let border=new Map(),nonManifold=0,misoriented=0;
 for(const rows of E.values()){if(rows.length>2)nonManifold++;if(rows.length===2&&rows[0][0]===rows[1][0])misoriented++;if(rows.length===1){const [a,b]=rows[0];if(!border.has(a))border.set(a,[]);if(!border.has(b))border.set(b,[]);border.get(a).push(b);border.get(b).push(a)}}
 let loops=[];let bseen=new Set(border.keys());while(bseen.size){let q=[bseen.values().next().value],s=[];bseen.delete(q[0]);while(q.length){let a=q.pop();s.push(a);for(const b of border.get(a))if(bseen.delete(b))q.push(b)}loops.push(s)}
 return {vertices:mesh.vertices.length,used:used.size,faces:mesh.faces.length,components,nonManifold,misoriented,boundaryLoops:loops.map(s=>({count:s.length,labels:s.map(i=>mesh.labels?.[i]??i),regular:s.every(i=>border.get(i).length===2)}))};
}
