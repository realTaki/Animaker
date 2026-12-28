// Character fixed-geometry candidate: guide displacement from six actual
// fit-camera hair-ID / source-dark adjacent gap estimates. No camera is
// used during authoring or runtime. Lower body of the right long lock,
// roots and the separately measured principal/splayed endpoints stay fixed.
const sat=x=>Math.max(0,Math.min(1,x)),s=x=>{x=sat(x);return x*x*(3-2*x)};
const targets=new Set(['right long lock','principal sweep','slim returning fork','splayed far fringe','last right narrow wisp']);
export function refineFringeFlow(d,name,mode){
 if(!['lock','groom','groom-safe'].includes(mode))throw Error('Unknown observed hair flow candidate');
 if(!targets.has(name)||(mode==='lock'&&name!=='right long lock')||(mode==='groom-safe'&&name==='last right narrow wisp'))return d.vertices;
 const V=d.vertices.map(p=>p.slice()),N=d.around,R=(V.length-2)/N;
 if(N!==12||!Number.isInteger(R)||R<3)throw Error('Unexpected physical section topology');
 const delta={
  'right long lock':[-.0144043,.00951923,.01610816],
  'principal sweep':[-.01029437,0,-.01305537],
  'splayed far fringe':[-.01361423,-.00317308,-.00047762],
  'last right narrow wisp':[.01028035,-.01586538,-.01797630]
 };
 for(let j=1;j<R;j++){
  const P=V.slice(j*N,(j+1)*N),C=P.reduce((a,p)=>a.map((v,k)=>v+p[k]/N),[0,0,0]),y=C[1];
  let w=0;
  if(name==='right long lock')w=s((y-.34)/.12)*s((.735-y)/.10);
  else if(name==='principal sweep')w=s((y-.365)/.12)*s((.77-y)/.14);
  else if(name==='splayed far fringe')w=s((y-.435)/.10)*s((.84-y)/.13);
  else if(name==='last right narrow wisp')w=s((.85-y)/.17)*s((y-.455)/.06);
  else if(name==='slim returning fork'){
   if(j===R-1)continue;
   // The actual returning fork's exposed right rail covers source skin
   // in multiple observed views. Narrow that rail without moving the
   // left rail into the principal sweep or moving the fitted endpoint.
   const a=Math.min(...P.map(p=>p[0])),b=Math.max(...P.map(p=>p[0])),w=s((y-.41)/.07)*s((.76-y)/.12);
   for(let k=0;k<N;k++)V[j*N+k]=[P[k][0]-.0065*w*(b-a>1e-7?(P[k][0]-a)/(b-a):0),P[k][1],P[k][2]];
   continue
  }
  if(name!=='last right narrow wisp'&&j===R-1)continue;
  if(w===0)continue;const a=delta[name];
  // The joint trial's actual splayed intersections were localized around
  // y .65-.74H; the true projected skin deficit max was +.000647H,
  // rather than an artistic judgment from a single image. Restore a
  // fixed physical depth margin at those section rings, leaving the
  // rejected wisp movement out of the selected-safe candidate.
  const margin=mode==='groom-safe'&&name==='splayed far fringe'?.0055*s((y-.60)/.045)*s((.79-y)/.05):0;
  for(let k=0;k<N;k++)V[j*N+k]=P[k].map((x,i)=>x+w*a[i]+(i===2?margin:0));
  // This endpoint is not separately observable; move it and its real
  // cap together if the source-facing wisp arc is intentionally bent.
  if(j===R-1&&name==='last right narrow wisp')V[V.length-1]=V.at(-1).map((x,i)=>x+w*a[i])
 }
 return V
}
