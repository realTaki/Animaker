// Renderer- and character-independent Catmull-Clark on explicit editable
// vertices and polygon faces. No parametric generator is needed to refine
// the mesh. Open boundaries are retained; nonmanifold input is rejected.
const add=(a,b)=>a.map((x,i)=>x+b[i]),mul=(a,s)=>a.map(x=>x*s),average=l=>mul(l.reduce(add,[0,0,0]),1/l.length);
export function subdivideMesh({vertices,faces}){
 const F=faces.map(f=>average(f.map(i=>vertices[i]))),E=new Map(),vf=vertices.map(()=>[]),ve=vertices.map(()=>[]);
 const key=(a,b)=>a<b?a+':'+b:b+':'+a;
 for(let f=0;f<faces.length;f++){
  const ids=faces[f];if(ids.length<3||new Set(ids).size!==ids.length)throw Error('degenerate polygon');
  ids.forEach((a,i)=>{const b=ids[(i+1)%ids.length];if(!vertices[a]||!vertices[b])throw Error('bad vertex slot');vf[a].push(f);
   let k=key(a,b),v=E.get(k);if(!v){v={a,b,faces:[],id:-1};E.set(k,v);ve[a].push(v);ve[b].push(v)}v.faces.push(f);if(v.faces.length>2)throw Error('nonmanifold edge');
  });
 }
 let out=vertices.map((p,i)=>{
  const edges=ve[i],border=edges.filter(e=>e.faces.length===1);
  if(border.length){if(border.length!==2)throw Error('nonmanifold boundary vertex');return mul(add(mul(p,6),add(...border.map(e=>vertices[e.a===i?e.b:e.a]))),1/8)}
  const n=edges.length;if(!n)throw Error('isolated vertex');
  const f=average(vf[i].map(j=>F[j])),r=average(edges.map(e=>average([vertices[e.a],vertices[e.b]])));
  return mul(add(add(f,mul(r,2)),mul(p,n-3)),1/n);
 });
 for(const e of E.values()){e.id=out.length;out.push(average([vertices[e.a],vertices[e.b],...e.faces.length===2?e.faces.map(i=>F[i]):[]]))}
 const faceStart=out.length;out.push(...F);
 let newFaces=[];
 for(let f=0;f<faces.length;f++){let ids=faces[f];ids.forEach((a,i)=>newFaces.push([a,E.get(key(a,ids[(i+1)%ids.length])).id,faceStart+f,E.get(key(ids[(i+ids.length-1)%ids.length],a)).id]));}
 return {vertices:out,faces:newFaces};
}
