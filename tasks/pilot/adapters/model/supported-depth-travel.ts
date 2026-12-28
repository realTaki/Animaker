import type {BufferGeometry} from 'three';
type V3=[number,number,number];
type Chart={y0:number;z0:number;rows:number;columns:number;step:number;sigmaCells:number;radiusCells:number};
export type WidthAt=(y:number,z:number)=>number|null;

/** Maximum bilateral half-width |X| on a regular (Y,Z) chart. Inputs are in
 * one rest frame with the symmetry plane at X=0. For an asymmetric support
 * bind separate side samples rather than treating this conservative maximum as
 * anatomy. Unfilled cells have zero width; outside the chart reports null.
 * Smoothing rounds sampling artifacts but is NOT a collision guarantee. */
export function bilateralWidthChart(g:BufferGeometry,opt:Chart):WidthAt{
 const {y0,z0,rows:ny,columns:nz,step,sigmaCells,radiusCells:r}=opt;
 if(![y0,z0,step,sigmaCells].every(Number.isFinite)||step<=0||sigmaCells<=0||
    ![ny,nz,r].every(Number.isSafeInteger)||ny<2||nz<2||r<0||r>64||ny*nz>4000000)throw Error('Invalid support grid');
 const P=g.getAttribute('position'),F=g.index,count=F?.count??P?.count;
 if(!P||P.itemSize!==3||!count||count%3)throw Error('Expected triangle support positions');
 for(let i=0;i<P.count;i++)if(![P.getX(i),P.getY(i),P.getZ(i)].every(Number.isFinite))throw Error('Nonfinite support vertex');
 const ix=(i:number)=>F?F.getX(i):i,Y=(j:number)=>y0+j*step,Z=(k:number)=>z0+k*step;
 let H=new Float64Array(ny*nz),hit=false;
 for(let i=0;i<count;i+=3){const a=ix(i),b=ix(i+1),c=ix(i+2);
  if([a,b,c].some(v=>!Number.isInteger(v)||v<0||v>=P.count))throw Error('Invalid support triangle index');
  const x=P.getX(a),y=P.getY(a),z=P.getZ(a),xb=P.getX(b),yb=P.getY(b),zb=P.getZ(b),xc=P.getX(c),yc=P.getY(c),zc=P.getZ(c);
  const j0=Math.max(0,Math.ceil((Math.min(y,yb,yc)-y0)/step)), j1=Math.min(ny-1,Math.floor((Math.max(y,yb,yc)-y0)/step)),k0=Math.max(0,Math.ceil((Math.min(z,zb,zc)-z0)/step)), k1=Math.min(nz-1,Math.floor((Math.max(z,zb,zc)-z0)/step));
  const den=(yb-y)*(zc-z)-(yc-y)*(zb-z);if(Math.abs(den)<step*step*1e-9)continue;
  for(let j=j0;j<=j1;j++)for(let k=k0;k<=k1;k++){
   const u=((Y(j)-y)*(zc-z)-(Z(k)-z)*(yc-y))/den,v=((Z(k)-z)*(yb-y)-(Y(j)-y)*(zb-z))/den;
   if(u<-.000001||v<-.000001||u+v>1.000001)continue;
   const id=j*nz+k;H[id]=Math.max(H[id],Math.abs(x+u*(xb-x)+v*(xc-x)));hit=true;
  }
 }
 if(!hit)throw Error('No valid support sample in requested chart');
 const weights=Array.from({length:2*r+1},(_,i)=>Math.exp(-.5*((i-r)/sigmaCells)**2)),sum=weights.reduce((a,b)=>a+b,0);
 for(let axis=0;axis<2;axis++){
  const B=new Float64Array(H.length);for(let j=0;j<ny;j++)for(let k=0;k<nz;k++){
   let v=0;for(let i=-r;i<=r;i++){const jj=axis?j:Math.max(0,Math.min(ny-1,j+i)),kk=axis?Math.max(0,Math.min(nz-1,k+i)):k;v+=weights[i+r]*H[jj*nz+kk];}B[j*nz+k]=v/sum;
  }H=B;
 }
 return (y,z)=>{const j=(y-y0)/step,k=(z-z0)/step,a=Math.floor(j),b=Math.floor(k);
  if(!Number.isFinite(j+k)||a<0||a>=ny-1||b<0||b>=nz-1)return null;
  const t=j-a,u=k-b;return (1-t)*((1-u)*H[a*nz+b]+u*H[a*nz+b+1])+t*((1-u)*H[(a+1)*nz+b]+u*H[(a+1)*nz+b+1]);
 };
}

type Travel={depth:number;gap:number;softness:number;derivativeStep:number;minDet:number;weight:(x:number,y:number,z:number)=>number};
/** Shared stationary depth edit for layered outside surfaces (cloth, hair).
 * Only use the increased support width. Near sheets follow the support;
 * sheets with spare air use part of it. This preserves at least gap on the
 * sampled chart wherever an original point had that clearance. Pre-existing
 * contacts, unsampled triangles, or animation still require separate QA. */
export function supportedDepthTravel(support:WidthAt,opt:Travel){
 const {depth,gap,softness,derivativeStep:e,minDet}=opt;
 if(![depth,gap,softness,e,minDet].every(Number.isFinite)||gap<0||softness<=0||e<=0||minDet<=0||minDet>=1)throw Error('Invalid supported depth edit');
 const weight=(x:number,y:number,z:number)=>{if(![x,y,z].every(Number.isFinite))throw Error('Nonfinite rest coordinate');const w=opt.weight(x,y,z);if(!Number.isFinite(w)||w<0||w>1)throw Error('Invalid travel weight');return w;};
 function point(x:number,y:number,z:number):V3{
  const dz=weight(x,y,z)*depth;if(dz===0)return [x,y,z];
  const zz=z+dz,h=support(y,z),n=support(y,zz);if(h===null||n===null||!Number.isFinite(h+n)||h<0||n<0)throw Error('Active edit lies outside a valid support chart');
  const span=Math.max(0,n-h),clear=Math.max(0,Math.abs(x)-h-gap);
  return [x+Math.sign(x)*span*Math.exp(-clear/(span+softness)),y,zz];
 }
 function frame(x:number,y:number,z:number,nx:number,ny:number,nz:number):[V3,V3]{
  if(![nx,ny,nz].every(Number.isFinite))throw Error('Nonfinite rest normal');
  if(weight(x,y,z)===0||depth===0)return [[x,y,z],[nx,ny,nz]];
  const d=(a:number,b:number,c:number)=>{const u=point(x+a*e,y+b*e,z+c*e),v=point(x-a*e,y-b*e,z-c*e);return u.map((m,k)=>(m-v[k])/(2*e));};
  const A=d(1,0,0),B=d(0,1,0),C=d(0,0,1),cross=(u:number[],v:number[])=>[u[1]*v[2]-u[2]*v[1],u[2]*v[0]-u[0]*v[2],u[0]*v[1]-u[1]*v[0]];
  const U=cross(B,C),V=cross(C,A),W=cross(A,B),det=A[0]*U[0]+A[1]*U[1]+A[2]*U[2];
  if(!(det>minDet))throw Error('Folded supported travel frame');
  const N=U.map((v,k)=>v*nx+V[k]*ny+W[k]*nz),L=Math.hypot(...N);
  return [point(x,y,z),N.map(v=>L?v/L:0) as V3];
 }
 return {point,frame};
}
