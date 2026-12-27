// Fixed object-space R75 crown form. A six-camera actual upper outer
// silhouette fit is recorded separately; three cameras are never fitted.
// The scalp, first physical ring, root cap and all prior head contact
// triangles touched by the unconstrained candidate are protected. Their
// actual triangle-connected neighbors have five-edge smooth falloff.
// Applies once to stable physical vertices, with no runtime camera input.
const params=[.05900418529525539,-.02199105021648921,.035773826393425544,.004012919676005263,.025564740948643305];
const sat=x=>Math.max(0,Math.min(1,x)),smooth=x=>{x=sat(x);return x*x*(3-2*x)};
export const crownFormAnchors={"inner crown overlap 1":[260,261,271,272,273,284,285,286,295,296,297,298,299,307,308,309,310,311,319,320,321,322],"inner crown overlap 2":[152,153,154,163,164,165,166,175,176,177,178,179,187,188,189,190,191,199,200,201,202,211,212,213,214,223,224,225,226,235,236,237],"inner crown overlap 3":[140,141,142,143,152,153,154,155,156,163,164,166,167,168,175,176,178,179,187,188,189,190,191,199,200,201,202,203,212,213,214,224,225],"inner crown overlap 4":[153,154,155,164,165,166,167,168,176,177,178,179,180,187,188,190,191,192,199,200,203,204,211,212,215,216,223,224,225,226,227,228,235,236,237,238,239,247,248,249,250,251,259,260,261,262,263],"inner crown overlap 5":[164,165,166,176,177,178,187,188,189,190,191,199,200,201,202,203,211,212,214,215,223,224,226,227,235,236,237,238,239,247,248,249,250,260,261,262],"inner crown overlap 12":[104,105,106,115,116,117,118,127,128,129,130,139,140,141,142],"inner crown overlap 13":[141,142,152,153,154,155,164,165,166,167,175,176,177,178,179,187,188,190,191,199,200,202,203,211,212,214,215,223,224,225,226,227,235,236,237,238,248],"inner crown overlap 15":[152,153,154,163,164,165,166,175,176,177,178,187,188,189,190,199,200,201,202,211,212,213,214,223,224,225],"inner crown overlap 16":[129,130,140,141,142,143,144,151,152,153,154,155,156,163,164,165,166,167,175,176,178,179,187,188,189,190,191,199,200,201,202,203,211,212,213],"left outward fringe sweep":[45,46,56,57,58,59,67,68,69,70,71,79,80,81,82,83,91,92,93,94,104,105,106,116,117,118,128,129],"right temple feather":[105,106,116,117,118,128,129,130,140,141,142,151,152,153,154,164,165,166,176,177,178,188,189],"rear mantle lock 3":[21,22,32,33,34,35,43,44,45,46,47],"rear mantle lock 4":[21,22,32,33,34,35,43,44,45,46,47,55,56,58,59],"rear mantle lock 5":[33,34,44,45,46,47,55,56,57,58,59,68,69,70,71],"rear mantle lock 6":[33,34,44,45,46],"rear mantle lock 7":[33,34,44,45,46]};
export function refineCrownForm(d,name,mode){
 if(mode!=='observed75')throw Error('Unknown crown refinement');
 const n=d.around,V=d.vertices,N=V.length,r=(N-2)/n;if(n!==12||!Number.isInteger(r)||r<3)throw Error('Invalid crown ribbon topology');
 const weights=new Float64Array(N).fill(1),lock=crownFormAnchors[name];
 if(lock){
  if(lock.some(i=>!Number.isInteger(i)||i<0||i>=N))throw Error('Stale crown contact anchor');
  const adj=Array.from({length:N},()=>new Set()),ix=d.indices||d.faces.flatMap(f=>f.slice(1,-1).flatMap((_,k)=>[f[0],f[k+1],f[k+2]]));
  for(let k=0;k<ix.length;k+=3)for(let a=0;a<3;a++){adj[ix[k+a]].add(ix[k+(a+1)%3]);adj[ix[k+a]].add(ix[k+(a+2)%3]);}
  const seen=new Set(lock);let edge=new Set(lock);for(const i of edge)weights[i]=0;
  for(let h=1;h<5;h++){const next=new Set();for(const i of edge)for(const j of adj[i])if(!seen.has(j))next.add(j);for(const j of next){weights[j]=smooth(h/5);seen.add(j)}edge=next;}
 }
 const [sx,sz,dx,dz,dy]=params;
 // Evaluate on the actual prior float32 physical coordinates, then
 // quantize the unconstrained field to match the measured candidate.
 return V.map((p,i)=>{if(i<n||i===N-2||!weights[i])return p;const [x,y,z]=p.map(Math.fround),f=i===N-1?1:smooth(Math.floor(i/n)/5);
  const w=f*smooth((y-.68)/.17)*smooth((1.115-y)/.06)*smooth((Math.hypot(x,z+.025)-.10)/.12);
  if(!w)return p;const a=[Math.fround(x+w*(sx*x+dx)),Math.fround(y+w*dy),Math.fround(z+w*(sz*(z+.025)+dz))];
  return [x+(a[0]-x)*weights[i],y+(a[1]-y)*weights[i],z+(a[2]-z)*weights[i]];});
}
