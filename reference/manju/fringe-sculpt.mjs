// Character-owned fixed guide edit. The original body/root data remain
// unchanged; each named rail receives a single anatomical-coordinate edit.
// No screen/camera input and no runtime viewpoint-dependent deformation.
const clamp=q=>Math.max(0,Math.min(1,q));
const ramp=q=>{q=clamp(q);return q*q*(3-2*q)};
export function sculptFringeGuide(guide,variant){
 if(!['observed40','observed43','observed44','observed45','observed47','observed48'].includes(variant))return guide;
 if(guide.name==='right long lock'){
  // The same side lock was too far posterior on all observed obliques.
  // Its root and its body have the same fixed coordinate map; the actual
  // guide cross-section becomes angular, not a camera-facing sheet.
  const weight=y=>ramp((.65-y)/.22)*ramp((y+.43)/.42);
  const map=(p,edge=0)=>{const w=weight(p[1]);return [p[0]-.047*w,p[1],p[2]+(.090-.036*edge-(edge===1?.047:0))*w]};
  return {...guide,rows:guide.rows.map(q=>q.map((p,k)=>map(p,k?1:-1))),rootExtension:guide.rootExtension?{...guide.rootExtension,centers:guide.rootExtension.centers.map(p=>map(p))}:null};
 }
 if(guide.name==='right stray'){
  const w=y=>ramp((y+.44)/.40);
  return {...guide,rows:guide.rows.map(q=>q.map(p=>[p[0]-.018*w(p[1]),p[1],p[2]+.061*w(p[1])]))};
 }
 const edit={
  'principal sweep':{center:[.018,-.033,.008],width:[.008,.030],start:.20,taper:.5},
  'central thin blade':{center:[.010,-.025,.004],width:[.013,.014],start:.20,taper:.6},
  'slim returning fork':{center:[-.002,-.008,-.021],width:[.017,.029],start:.08,taper:.55},
  'splayed far fringe':{center:[.028,-.011,-.034],width:[.016,.016],start:.2,taper:.5},
  'last right narrow wisp':{center:[.008,-.020,.005],width:[.006,.024],start:.2,taper:.45},
  'inner crown overlap 17':{center:[-.045,0,.002],width:[.002,-.025],start:.10,taper:.6},
  'right temple feather':{center:[-.044,-.048,.237],width:[.010,.002],start:.23,taper:.5},
  'left outward fringe sweep':{center:[-.029,-.039,.004],width:[0,0],start:.45,taper:.6},
  'left temple underlock':{center:[-.010,-.016,.002],width:[.004,-.008],start:.35,taper:.6},
 }[guide.name];
 if(!edit)return guide;
 if(variant==='observed40'&&guide.name==='left outward fringe sweep')edit.width=[.003,.010];
 let rows=guide.rows.map((pair,i)=>{
  const t=i/(guide.rows.length-1),s=ramp((t-edit.start)/(1-edit.start)),breadth=ramp((t-edit.start)/(variant==='observed40'&&guide.name==='left outward fringe sweep'?(.44-edit.start):Math.max(.01,.44-edit.start)))*Math.pow(Math.max(0,1-t),edit.taper);
  return pair.map((p,k)=>p.map((v,j)=>v+s*edit.center[j]+(j===0?breadth*(k===0?-edit.width[0]:edit.width[1]):0)))
 });
 if(guide.name==='right temple feather'){
  // A smooth spatial curl from supported crown toward the independently
  // triangulated point in front of the ear. A late translation alone
  // produced a kink and a folded tab, so replace the distal guide pairs.
  const curl=[
   [[.396,.576,.244],[.052,.004,-.089]],
   [[.410,.517,.239],[.048,.004,-.079]],
   [[.430,.467,.221],[.043,.003,-.063]],
   [[.457,.427,.194],[.040,.001,-.046]],
   [[.487,.396,.167],[.035,-.001,-.032]],
   [[.521,.379,.147],[.026,-.001,-.018]],
   [[.549,.376,.139],[.014,0,-.008]],
   [[.570,.382,.142],[.00055,0,-.0001]]
  ];
  rows=[...guide.rows.slice(0,6),...curl.map(([c,w])=>[-1,1].map(e=>c.map((v,j)=>v+e*w[j])))];
 }
 if(guide.name==='inner crown overlap 17'){
  rows=rows.map((pair,i)=>pair.map((p,k)=>p.map((v,j)=>j===0?v-(k===1?.035:.012)*Math.sin(Math.PI*Math.min(1,i/15)):v)));
 }
 return {...guide,rows}
}

// Bounded fixed-space posterior silhouette map. The observed same-side
// real video is fuller high on the crown but substantially too broad in
// our previous descending posterior locks. Keep all layer roots coherent
// using the same smooth scalar mapping, never reframe by camera angle.
function posteriorTargetPoint(p){
 const [x,y,z]=p,w=ramp((-z-.10)/.27);
 const dz=w*(.112*ramp((.61-y)/.53)-.026*Math.exp(-.5*((y-.86)/.14)**2));
 return [x,y,z+dz];
}
export function observedPosteriorPoint(p,variant,back=null){
 if(!['observed43','observed44','observed45','observed47','observed48'].includes(variant))return p.slice();
 const [x,y,z]=p,w=ramp((-z-.10)/.27);
 let dz=w*(.112*ramp((.61-y)/.53)-.026*Math.exp(-.5*((y-.86)/.14)**2));
 if(dz>0&&back){
  const surface=back(x,y);
  if(surface!==null)dz=Math.min(dz,.62*Math.max(0,surface-z-.006));
 }
 return [x,y,z+dz];
}
// Preserve every truly attached cross-section and its immediate neighbor.
// Existing rooted hair/skin contacts can then remain bit-exact instead of
// altering a triangle solely because one of its three vertices could move.
export function constrainedPosteriorRibbon(data,back){
 const N=data.around,R=data.stations+1,V=data.vertices;
 if(!back||!N||V.length!==N*R+2)throw Error('Observed ribbon topology');
 const target=V.map(p=>posteriorTargetPoint(p));
 let scales=[];
 for(let j=0;j<R;j++){
  let f=1;
  for(let k=j*N;k<(j+1)*N;k++){
   const p=V[k],dz=target[k][2]-p[2];if(dz<=0)continue;
   const b=back(p[0],p[1]);if(b===null)continue;
   const room=b-p[2]-.022;
   f=Math.min(f,Math.max(0,.59*room/dz));
  }
  scales.push(Math.min(1,f));
 }
 const F=scales.map((v,j)=>Math.min(v,scales[j-1]??1,scales[j+1]??1,.45+.55*(scales[j-2]??1),.45+.55*(scales[j+2]??1),.80+.20*(scales[j-3]??1),.80+.20*(scales[j+3]??1)));
 return V.map((p,k)=>{
  const j=k===V.length-2?0:k===V.length-1?R-1:Math.floor(k/N),dz=target[k][2]-p[2];
  return [p[0],p[1],p[2]+dz*(dz>0?F[j]:1)];
 });
}

// Direct fixed 3D root-only deformation on the existing solid. This
// avoids resampling the arclength sweep and preserves the actual distal
// part vertices, indices and UVs exactly.
export function tuckRoseRoot(p){return [p[0],p[1],p[2]+.025*ramp((p[1]+.20)/.22)];}
