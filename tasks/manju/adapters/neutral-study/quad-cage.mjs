// A small EDITABLE, symmetric coarse control cage for a head seed. The
// interpolation is local Catmull-Rom on a regular tensor lattice. It is a
// single object-space deformation; no camera, pose or image is accepted.
// Explicit sculpted meshes can also use the same topology without this cage.
export function cardinalWeights(u,n){
 const q=Math.max(0,Math.min(1,u))*(n-1),i=Math.floor(q),t=q-i,t2=t*t,t3=t2*t;
 const w=[-.5*t+t2-.5*t3,1-2.5*t2+1.5*t3,.5*t+2*t2-1.5*t3,-.5*t2+.5*t3];
 const b=[];for(let j=0;j<4;j++)b.push([Math.max(0,Math.min(n-1,i+j-1)),w[j]]);
 return b;
}
export function createQuadCage({width_controls:W,depth_controls:Z}){
 const N=W.length,M=Z[0].length;
 if(N<4||M<4||Z.length!==N||W.some(r=>r.length!==3)||Z.some(r=>r.length!==M))throw new Error('Invalid cage lattice');
 const yh=(y)=>cardinalWeights(y,N);
 function widthScale(y,theta){
  const c=Math.cos(theta),b=yh(y);let k=1;
  for(const [i,w] of b)k+=w*(W[i][0]+W[i][1]*c*c+W[i][2]*c*c*c);return k;
 }
 function depthShift(y,theta){
  const a=yh(y),b=cardinalWeights(Math.acos(Math.cos(theta))/Math.PI,M);let z=0;
  for(const [i,u] of a)for(const [j,v] of b)z+=u*v*Z[i][j];return z;
 }
 function apply(x,y,z,theta){return [x*widthScale(y,theta),y,z+depthShift(y,theta)]}
 function skinAtX(x,y,r,seedSkinZ){
  const a=Math.abs(x);let l=0,h=Math.PI/2;
  for(let i=0;i<18;i++){const t=(l+h)/2;if(r*Math.sin(t)*widthScale(y,t)<a)l=t;else h=t}
  const theta=(l+h)/2;
  const x0=Math.sign(x)*r*Math.sin(theta);return seedSkinZ(x0,y)+depthShift(y,theta);
 }
 return Object.freeze({apply,skinAtX,widthScale,depthShift});
}
