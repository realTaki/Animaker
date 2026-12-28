/** Frozen attachment controls for a parent cage. Uses only labelled topology;
 * no character name, vertex positions, units or camera. */
type Faces=readonly (readonly number[])[];
function topology(count:number,faces:Faces){
 if(!Number.isSafeInteger(count)||count<3||!faces.length)throw Error('Invalid topology size');
 const neighbors=Array.from({length:count},()=>new Set<number>()),supports=Array.from({length:count},(_,i)=>new Set([i]));
 const edgeIds=new Map<string,number>(),edges:Set<number>[]=[],incidences:number[]=[];
 for(const f of faces){
  if(f.length<3||new Set(f).size!==f.length||f.some(i=>!Number.isInteger(i)||i<0||i>=count))throw Error('Invalid cage polygon');
  for(let j=0;j<f.length;j++){
   const a=f[j],b=f[(j+1)%f.length];neighbors[a].add(b);neighbors[b].add(a);
   for(const id of f)supports[a].add(id);
   const key=a<b?a+':'+b:b+':'+a;let k=edgeIds.get(key);
   if(k===undefined){k=edges.length;edgeIds.set(key,k);edges.push(new Set());incidences.push(0);}
   incidences[k]++;for(const id of f)edges[k].add(id);
  }
 }
 return {neighbors,supports,edges,incidences};
}
function valid(ids:readonly number[],n:number){if(ids.some(i=>!Number.isInteger(i)||i<0||i>=n))throw Error('Unknown semantic anchor ID');}
/** Exact support IDs of selected one-level smooth Catmull–Clark vertices.
 * The evaluator in subdivision-patch emits original/edge/face points in
 * source face iteration order. Not for boundary rules or arbitrary remeshes. */
export function levelOneControlPins(count:number,faces:Faces,refinedIds:readonly number[]):number[]{
 const {supports,edges,incidences}=topology(count,faces);if(incidences.some(v=>v!==2))throw Error('Expected a closed two-manifold edge neighborhood');const n=count+edges.length+faces.length;valid(refinedIds,n);
 const result=new Set<number>();for(const i of refinedIds){
  const s=i<count?supports[i]:i<count+edges.length?edges[i-count]:faces[i-count-edges.length];
  for(const v of s)result.add(v);
 }
 return [...result].sort((a,b)=>a-b);
}
/** 0 means fixed, 1 means full edit. Entry k belongs to every vertex at
 * exactly k source-edge steps from the union of the anchors; anything farther
 * has weight 1. No dependence on mesh scale or a Euclidean cutoff. */
export function pinnedCageWeights(count:number,faces:Faces,ids:readonly number[],falloff:readonly number[]){
 if(!falloff.length||falloff[0]!==0||falloff.some((v,i)=>!Number.isFinite(v)||v<0||v>1||i>0&&v<falloff[i-1]))throw Error('Invalid pin falloff');
 const {neighbors}=topology(count,faces);valid(ids,count);
 const w=new Float64Array(count).fill(1),seen=new Uint8Array(count);
 let frontier=[...new Set(ids)];for(const i of frontier)seen[i]=1;
 for(const v of falloff){const next:number[]=[];for(const id of frontier){w[id]=v;for(const j of neighbors[id])if(!seen[j]){seen[j]=1;next.push(j);}}frontier=next;}
 return w;
}
