const sat=x=>Math.max(0,Math.min(1,x)),ramp=x=>{x=sat(x);return x*x*(3-2*x)};
// Actual original near-side images have a continuous dark outer curtain
// behind the ear, roughly .20 H farther forward than the old edge. Broaden
// only the forward half of the two already-rooted rear edge locks. Keep
// their root/tip geometry and far-back profile; never paint over the skin.
export function drawRearSideCurtain(d,sign,skin){
 if(typeof skin!=='function'||Math.abs(sign)!==1)throw Error('Fixed anatomical side sampler required');
 const V=d.vertices.map(p=>p.slice()),N=d.around,R=d.stations+1;
 if(d.sections.length!==R||V.length!==N*R+2)throw Error('Side curtain topology');
 const fixed=V.map(p=>p.slice()),scales=Array(R).fill(1);
 for(let j=1;j<R-1;j++){
  const P=V.slice(j*N,(j+1)*N),C=P.reduce((a,p)=>a.map((v,k)=>v+p[k]/N),[0,0,0]);
  const w=ramp((.64-C[1])/.22)*ramp((C[1]+.29)/.24)*(1-.50*Math.exp(-.5*((C[1]-.31)/.08)**2)),lo=Math.min(...P.map(p=>p[2])),hi=Math.max(...P.map(p=>p[2]));
  if(w===0||hi-lo<1e-6)continue;
  for(let k=0;k<N;k++){
   const [x,y,z]=P[k],front=(z-lo)/(hi-lo),dz= .17*w*front;
   V[j*N+k]=[x+sign*.034*w*front,y,z+dz];
  }
 }
 {
  // Keep the actual ear/head volume uncovered: reduce a whole section's
  // advance if the fixed lateral anatomical projection would enter the
  // skin. Include a smooth two-ring buffer to keep the triangulated
  // interpolation clear as well. The actual exact triangle gate remains
  // an independent requirement, not replaced by this vertex test.
  for(let j=1;j<R-1;j++){
   const test=s=>fixed.slice(j*N,(j+1)*N).every((p,i)=>{
    const q=p.map((v,k)=>v+s*(V[j*N+i][k]-v)),b=skin(q[2],q[1]);
    return b===null||sign*(q[0]-b)>.012;
   });
   if(test(1))continue;
   if(!test(0)){scales[j]=0;continue}
   let lo=0,hi=1;for(let k=0;k<18;k++){let m=(lo+hi)*.5;if(test(m))lo=m;else hi=m}scales[j]=lo;
  }
  const S=scales.map((s,j)=>Math.min(s,scales[j-1]??1,scales[j+1]??1,.40+.60*(scales[j-2]??1),.40+.60*(scales[j+2]??1),.75+.25*(scales[j-3]??1),.75+.25*(scales[j+3]??1)));
  for(let j=1;j<R-1;j++)for(let k=0;k<N;k++){const i=j*N+k;V[i]=fixed[i].map((v,k)=>v+S[j]*(V[i][k]-v))}
 }
 {
  // Sculpt material thickness on the inside half of the existing side
  // curtain cross-sections. The outermost face and all former roots/tips
  // remain fixed. This both fits the flatter hair and removes unnecessary
  // penetrations into the distinct inner rose/outer mantle layers.
  for(let j=1;j<R-1;j++){
   const W=V.slice(j*N,(j+1)*N),outer=Math.max(...W.map(p=>sign*p[0])),w=sat(Math.max(...W.map((p,k)=>p[2]-fixed[j*N+k][2]))/.17);
   for(let k=0;k<N;k++){const i=j*N+k;V[i][0]=sign*(outer-(outer-sign*V[i][0])*(1-.55*w))}
  }
 }

 return V;
}
