/** An editable, compactly supported rest-space sculpt. One tabulated sequence
 * of bilateral section handles moves the outer region of a mesh without
 * changing vertex IDs, UVs or skin weights. The same field can span two
 * independently rigged surfaces where they meet. Y in metres; XYZ edits in mm. */
export type SectionSculpt={rows:number[][];depthBlend:number[];lateralSpan:number};
export function localSectionSculpt(s:SectionSculpt){
 const r=s.rows;if(r.length<3||r.some((v,i)=>v.length!==3||v.some(x=>!Number.isFinite(x))||i&&v[0]<=r[i-1][0])||s.depthBlend.length!==2||s.depthBlend[0]<=s.depthBlend[1]||s.lateralSpan<=0)throw Error('Invalid region control cage');
 const clip=(x:number)=>Math.max(0,Math.min(1,x)),soft=(t:number)=>{t=clip(t);return t*t*(3-2*t);};
 const value=(y:number,k:number)=>{if(y<=r[0][0]||y>=r.at(-1)![0])return 0;let i=0;while(i+2<r.length&&y>r[i+1][0])i++;
  const A=r[i],B=r[i+1],h=B[0]-A[0],u=(y-A[0])/h,v=1-u;
  const slope=(i:number)=>{if(i===0||i===r.length-1)return 0;const p=(r[i][k]-r[i-1][k])/(r[i][0]-r[i-1][0]),q=(r[i+1][k]-r[i][k])/(r[i+1][0]-r[i][0]);return p*q<=0?0:2*p*q/(p+q);};
  return v*v*(1+2*u)*A[k]+u*u*(3-2*u)*B[k]+h*(u*v*v*slope(i)-u*u*v*slope(i+1));};
 return (x:number,y:number,z:number):[number,number,number]=>{const k=soft((s.depthBlend[0]-z)/(s.depthBlend[0]-s.depthBlend[1]))*.001;
  return [x+k*value(y,2)*Math.tanh(x/s.lateralSpan),y,z-k*value(y,1)];};
}
