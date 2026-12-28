import type {Stamp} from '../../../../base/model/sculpt';
export type PatchPoint=[number,number,number];
export type Patch={vertices:PatchPoint[];faces:number[][];labels?:Record<string,number>;regions?:string[];loops?:Record<string,number[][]>};
const mean=(pts:PatchPoint[]):PatchPoint=>[0,1,2].map(k=>pts.reduce((a,p)=>a+p[k],0)/pts.length) as PatchPoint;
/** Catmull-Clark on a local closed feature. Existing control IDs remain at the
 * beginning of every level; new face/edge IDs are appended deterministically.
 * Edit one character's source controls, not this evaluator. */
export function subdividePatch(mesh:Patch,levels:number){
 if(!Number.isInteger(levels)||levels<0||levels>4)throw Error('Unsupported subdivision level');
 let vs=mesh.vertices.map(p=>[...p] as PatchPoint),faces=mesh.faces.map(f=>[...f]);const labels={...mesh.labels};let regions=mesh.regions?.slice();if(regions&&regions.length!==faces.length)throw Error("Unbound face regions");let loops:Record<string,number[][]>=Object.fromEntries(Object.entries(mesh.loops??{}).map(([k,rs])=>[k,rs.map(r=>[...r])]));
 for(let step=0;step<levels;step++){
  const centres=faces.map(f=>mean(f.map(i=>vs[i]))),incident=vs.map(()=>[] as number[]),edgeList=vs.map(()=>[] as number[]);
  const edges:{a:number,b:number,faces:number[]}[]=[],lookup=new Map<string,number>();const edge=(a:number,b:number)=>a<b?a+':'+b:b+':'+a;
  for(let fi=0;fi<faces.length;fi++){const face=faces[fi];if(face.length<3||new Set(face).size!==face.length)throw Error('Invalid control face');for(let j=0;j<face.length;j++){
   const a=face[j],b=face[(j+1)%face.length];if(!vs[a]||!vs[b])throw Error('Unknown control ID');incident[a].push(fi);const key=edge(a,b);let e=lookup.get(key);
   if(e===undefined){e=edges.length;lookup.set(key,e);edges.push({a,b,faces:[]});edgeList[a].push(e);edgeList[b].push(e);}edges[e].faces.push(fi);}}
  if(edges.some(e=>e.faces.length!==2))throw Error('Expected a closed, two-manifold control cage');
  const nv=vs.map((p,i)=>{const n=incident[i].length;if(n<3||n!==edgeList[i].length)throw Error('Non-manifold vertex');
   const f=mean(incident[i].map(k=>centres[k])),r=mean(edgeList[i].map(k=>mean([vs[edges[k].a],vs[edges[k].b]])));return [0,1,2].map(k=>(f[k]+2*r[k]+(n-3)*p[k])/n) as PatchPoint;});
  const ei=nv.length;nv.push(...edges.map(e=>mean([vs[e.a],vs[e.b],centres[e.faces[0]],centres[e.faces[1]]])));const ci=nv.length;nv.push(...centres);
  const nf:number[][]=[];for(let fi=0;fi<faces.length;fi++){const f=faces[fi];for(let j=0;j<f.length;j++)nf.push([f[j],ei+lookup.get(edge(f[j],f[(j+1)%f.length]))!,ci+fi,ei+lookup.get(edge(f[(j+f.length-1)%f.length],f[j]))!]);}
  const refined:typeof loops={};
  for(const [key,rings] of Object.entries(loops))refined[key]=rings.map(r=>r.flatMap((a,i)=>{
   const e=lookup.get(edge(a,r[(i+1)%r.length]));if(e===undefined)throw Error('Loop is not a cage edge: '+key);return [a,ei+e];}));
  if(regions)regions=faces.flatMap((f,i)=>f.map(()=>regions![i]));loops=refined;vs=nv;faces=nf;
 }
 return {vertices:vs,faces,labels,loops,regions};
}
export function meshPatch(mesh:Patch):Stamp{
 const p=mesh.vertices,idx:number[]=[],norm=p.map(()=>[0,0,0]);
 for(const f of mesh.faces)for(let j=1;j<f.length-1;j++){const [a,b,c]=[f[0],f[j],f[j+1]],u=p[b].map((k,i)=>k-p[a][i]),v=p[c].map((k,i)=>k-p[a][i]);const n=[u[1]*v[2]-u[2]*v[1],u[2]*v[0]-u[0]*v[2],u[0]*v[1]-u[1]*v[0]];idx.push(a,b,c);
  for(const l of [a,b,c])for(let i=0;i<3;i++)norm[l][i]+=n[i];}
 return {position:p.flat(),normal:norm.flatMap(n=>{const l=Math.hypot(...n)||1;return n.map(k=>k/l);}),index:idx,uv:p.flatMap(()=>[0,0])};
}
