// Character-owned spatial refinement of three already attached locks.
// The reliable frontal/oblique source shows a continuous, finely divided
// centre sweep rather than the open orange diamond between the middle
// strands and the wide right brow covering. This operates on actual
// transported solid sections, not projected images or camera state.
const sat=x=>Math.max(0,Math.min(1,x)),ramp=x=>{x=sat(x);return x*x*(3-2*x)};
export function refineFringeForm(d,name){
 const V=d.vertices.map(p=>p.slice()),N=d.around,R=d.stations+1;
 if(V.length!==N*R+2||d.sections.length!==R)throw Error('Fringe form topology');
 for(let j=1;j<R;j++){
  const P=V.slice(j*N,(j+1)*N),C=P.reduce((a,p)=>a.map((v,k)=>v+p[k]/N),[0,0,0]),xmin=Math.min(...P.map(p=>p[0])),xmax=Math.max(...P.map(p=>p[0])),span=xmax-xmin;
  if(name==='slim returning fork'&&j<R-1){
   // Join the central sweeping locks through a tapered, physically rear
   // layer. Fill the unsupported long gap; preserve both root and tip.
   const w=ramp((C[1]-.43)/.10)*ramp((.80-C[1])/.15);
   for(let k=0;k<N;k++){const p=P[k],u=span>1e-6?(xmax-p[0])/span:0;V[j*N+k]=[p[0]-.043*w*u,p[1],p[2]+.004*w*u]}
  }else if(name==='splayed far fringe'&&j<R-1){
   // Remove the wide distal slab near the brow; the independently
   // measured endpoint and inner rail stay in their existing locations.
   const w=ramp((C[1]-.45)/.075)*ramp((.73-C[1])/.12);
   for(let k=0;k<N;k++){const p=P[k],u=span>1e-6?(p[0]-xmin)/span:0;V[j*N+k]=[p[0]-.031*w*u,p[1]+.012*w*u,p[2]]}
  }else if(name==='last right narrow wisp'){
   // Its source tip is not separately identifiable behind the temple.
   // A conservative transverse height correction lets the short side
   // strand arc into the longer temple layer instead of a blunt block.
   const w=ramp((.76-C[1])/.31);
   for(let k=0;k<N;k++)V[j*N+k]=[P[k][0]+.009*w,P[k][1]+.072*w,P[k][2]-.012*w];
   if(j===R-1){const p=V.at(-1);V[V.length-1]=[p[0]+.009*w,p[1]+.072*w,p[2]-.012*w]}
  }
 }
 if(name==='slim returning fork'){
  // Actual R66 crossings from the newly joined inner rail into the main
  // sweep occupy x≈0, y=.61..73. A physical rear layer offset only on
  // those sections restores separate surfaces and keeps the skin clear.
  for(const p of V){const [x,y,z]=p,w=ramp((y-.54)/.08)*ramp((.80-y)/.08)*ramp((.080-x)/.055);p[2]=z-.032*w}
 }
 if(name==='last right narrow wisp'){
  // Reduce inside material thickness of the side wisp to preserve its
  // outside radial edge while naturally separating the underlying crown.
  for(let j=1;j<R-1;j++){
   const P=V.slice(j*N,(j+1)*N),C=P.reduce((a,p)=>a.map((v,k)=>v+p[k]/N),[0,0,0]),r=Math.hypot(C[0],C[2]),n=[C[0]/r,0,C[2]/r],q=P.map(p=>p[0]*n[0]+p[2]*n[2]),outer=Math.max(...q);
   const w=ramp((C[1]-.47)/.13)*ramp((.82-C[1])/.12);
   for(let k=0;k<N;k++)V[j*N+k]=P[k].map((v,i)=>v+(outer-q[k])*n[i]*.50*w);
  }
 }
 return V;
}
