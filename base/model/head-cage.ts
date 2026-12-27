/** A stationary low-frequency, bilateral head cage. Rows are ordered crown
 * to chin, columns front to back. Each control is a radial displacement in
 * mm; adjacent sectors share a C2 cubic B-spline. Positive means outward.
 * No frame, camera, portrait or per-feature paint is needed at runtime. */
export type HeadCage={restY:number[];centerZ:number[];radialMm:number[][]};
export function headCage(s:HeadCage){
 const rows=s.radialMm.length,cols=s.radialMm[0]?.length??0;
 if(rows<4||cols<4||s.restY.length!==2||s.restY[1]<=s.restY[0]||s.centerZ.length!==rows||s.radialMm.some(r=>r.length!==cols||r.some(v=>!Number.isFinite(v))))throw Error('Invalid cranial cage');
 const H=s.restY[1]-s.restY[0],clip=(a:number,M:number)=>Math.max(0,Math.min(M,a)),even=(a:number,M:number)=>a<0?-a:a>M?2*M-a:a;
 function basis(t:number,N:number,mirror:boolean){t=clip(t,1)*(N-1);const i=Math.floor(t),u=t-i,p=1-u;
  return {i:[i-1,i,i+1,i+2].map(j=>mirror?even(j,N-1):clip(j,N-1)),w:[p**3/6,(3*u**3-6*u*u+4)/6,(-3*u**3+3*u*u+3*u+1)/6,u**3/6]};}
 // The cubic tensor surface is unchanged; precompute a sub-millimetre lookup
 // for the SDF mesher that samples it millions of times.
 const ny=160,na=160,lookup=new Float64Array((ny+1)*(na+1)),centers=new Float64Array(ny+1);
 for(let i=0;i<=ny;i++){const v=basis(i/ny,rows,false);centers[i]=v.i.reduce((a,k,j)=>a+v.w[j]*s.centerZ[k],0);
  for(let j=0;j<=na;j++){const b=basis(j/na,cols,true);let d=0;for(let n=0;n<4;n++)for(let m=0;m<4;m++)d+=v.w[n]*b.w[m]*s.radialMm[v.i[n]][b.i[m]];lookup[i*(na+1)+j]=d;}}
 function point(x:number,y:number,z:number,inverse:boolean):[number,number,number]{const h=clip((s.restY[1]-y)/H,1),sy=h*ny,iy=Math.min(ny-1,Math.floor(sy)),fy=sy-iy,center=centers[iy]+fy*(centers[iy+1]-centers[iy]),zz=z-center,rr=Math.hypot(x,zz);
 if(rr<1e-9||h<=0||h>=1)return [x,y,z];const a=Math.atan2(Math.abs(x),zz)*na/Math.PI,j=Math.min(na-1,Math.floor(a)),fa=a-j,k0=iy*(na+1)+j,k1=k0+na+1;
 let d=(1-fy)*((1-fa)*lookup[k0]+fa*lookup[k0+1])+fy*((1-fa)*lookup[k1]+fa*lookup[k1+1]);
 const u=clip(rr/(H*.15),1),fade=u*u*(3-2*u),tip=clip(Math.min(h,1-h)/.075,1);d*=.001*fade*tip*tip*(3-2*tip)*(inverse?-1:1);
 const k=(rr+d)/rr;return [k*x,y,center+k*zz];}
 function normal(x:number,y:number,z:number,nx:number,ny:number,nz:number):[number,number,number]{
  const e=H*1e-5,p=point(x,y,z,false),d=(a:number[])=>a.map((v,i)=>(v-p[i])/e);
  const a=d(point(x+e,y,z,false)),b=d(point(x,y+e,z,false)),c=d(point(x,y,z+e,false));
  const cr=(a:number[],b:number[])=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]],u=cr(b,c),v=cr(c,a),w=cr(a,b);const n=u.map((r,i)=>r*nx+v[i]*ny+w[i]*nz),l=Math.hypot(...n)||1;return [n[0]/l,n[1]/l,n[2]/l];}
 return {normal,forward:(x:number,y:number,z:number)=>point(x,y,z,false),inverse:(x:number,y:number,z:number)=>point(x,y,z,true)};
}
