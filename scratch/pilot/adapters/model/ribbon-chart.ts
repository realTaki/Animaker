import {assertSimpleBrush} from './brush-polygon';
type V2=[number,number];
/** Mesh a simple planar calligraphic outline by ordered cross-sections, before
 * lifting it onto a curved lid. Neighbouring strips share the union of their
 * actual rail vertices, including where a brush barb splits a concavity.
 * No long Earcut chord crosses several regions of changing surface depth. */
export function ribbonChart(poly:V2[],along:number,across:number){
 assertSimpleBrush(poly);if(![along,across].every(k=>Number.isFinite(k)&&k>0))throw Error('Invalid ribbon cell spacing');
 const xmin=Math.min(...poly.map(p=>p[0])),xmax=Math.max(...poly.map(p=>p[0])),ymin=Math.min(...poly.map(p=>p[1])),ymax=Math.max(...poly.map(p=>p[1]));
 if(poly.length>512||(xmax-xmin)/along>1024||(ymax-ymin)/across>1024)throw Error('Ribbon resolution exceeds budget');
 const xx=[...new Set(poly.map(p=>p[0]))].sort((a,b)=>a-b),tol=1e-8*(xx.at(-1)!-xx[0]),xs=[xx[0]];
 for(let i=1;i<xx.length;i++){const a=xx[i-1],b=xx[i],n=Math.ceil((b-a)/along);for(let j=1;j<=n;j++)xs.push(j===n?b:a+(b-a)*j/n);}
 const breaks=xs.map(()=>[] as number[]),slabs:{i:number;left:V2;right:V2}[]=[];
 const edges=poly.map((a,i)=>({a,b:poly[(i+1)%poly.length]})).filter(e=>e.a[0]!==e.b[0]);
 const edgeY=(e:typeof edges[number],x:number)=>e.a[1]+(e.b[1]-e.a[1])*(x-e.a[0])/(e.b[0]-e.a[0]);
 for(let i=0;i+1<xs.length;i++){const x=(xs[i]+xs[i+1])/2,hit=edges.filter(e=>x>Math.min(e.a[0],e.b[0])&&x<Math.max(e.a[0],e.b[0])).sort((a,b)=>edgeY(a,x)-edgeY(b,x));
   if(hit.length%2)throw Error('Unpaired cross-section in brush polygon');
   for(let j=0;j<hit.length;j+=2){const cut=(p:number):V2=>[edgeY(hit[j],p),edgeY(hit[j+1],p)];
    const left=cut(xs[i]),right=cut(xs[i+1]);breaks[i].push(...left);breaks[i+1].push(...right);slabs.push({i,left,right});
   }
 }
 const v:V2[]=[],tri:number[]=[];
 const rows=breaks.map((a,i)=>{a.sort((u,v)=>u-v);const b=a.filter((x,j)=>!j||x-a[j-1]>tol),Y=[b[0]];
  for(let j=1;j<b.length;j++){const n=Math.ceil((b[j]-b[j-1])/across);for(let k=1;k<=n;k++)Y.push(k===n?b[j]:b[j-1]+(b[j]-b[j-1])*k/n);}
  return Y.map(y=>{const id=v.length;v.push([xs[i],y]);return id;});});
 const norm=(y:number,lr:V2)=>(y-lr[0])/Math.max(tol,lr[1]-lr[0]);
 for(const {i,left,right} of slabs){const cut=(row:number[],r:V2)=>row.filter(id=>v[id][1]>=r[0]-tol&&v[id][1]<=r[1]+tol);
   const A=cut(rows[i],left),B=cut(rows[i+1],right);if(!A.length||!B.length)throw Error('Absent brush station');
   let j=0,k=0;while(j+1<A.length||k+1<B.length){
    if(k+1<B.length&&(j+1===A.length||norm(v[B[k+1]][1],right)<=norm(v[A[j+1]][1],left))){tri.push(A[j],B[k],B[k+1]);k++;}
    else{tri.push(A[j],B[k],A[j+1]);j++;}}
 }
 // Remove sample stations outside/inside a brush cut-out that no slab used.
 const used=[...new Set(tri)],ids=new Map(used.map((id,i)=>[id,i]));
 return {vertices:used.map(i=>v[i]),indices:tri.map(i=>ids.get(i)!)};
}
