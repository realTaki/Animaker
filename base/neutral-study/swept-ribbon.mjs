// A guide-pair loft for real thick, curly layers: sample a center path,
// transport its section frame and close both endpoints. The old tracedLock
// surface is left unchanged for existing authored profiles. No camera.
import * as T from 'three';
const sat=x=>Math.max(0,Math.min(1,x));
const lerp=(a,b,t)=>a+(b-a)*t;
const V=p=>new T.Vector3(...p);
function sampleGuides(rows,normal,depth,samples){
 const source=rows.map(([a,b])=>({a:V(a),b:V(b)}));
 const centers=source.map(({a,b})=>a.clone().lerp(b,.5));
 const path=new T.CatmullRomCurve3(centers,false,'centripetal');
 path.arcLengthDivisions=800;
 let previous=null;
 const d=V(normal).normalize(),sections=[];
 for(let i=0;i<=samples;i++){
  const u=i/samples,t=path.getUtoTmapping(u),slot=t*(source.length-1),j=Math.min(source.length-2,Math.floor(slot)),k=slot-j;
  const tangent=path.getTangent(t).normalize(),center=path.getPoint(t);
  const s0=source[j].b.clone().sub(source[j].a),s1=source[j+1].b.clone().sub(source[j+1].a);
  // Keep requested width through a curved guide, but project its direction
  // into the true section plane. Transport the previous frame to avoid flips.
  const width=Math.max(.00025,lerp(s0.length(),s1.length(),k)*.5);
  const want=s0.lerp(s1,k);want.addScaledVector(tangent,-want.dot(tangent));
  let side=previous?previous.clone().addScaledVector(tangent,-previous.dot(tangent)):want.clone();
  if(side.lengthSq()<1e-10)side=d.clone().cross(tangent);
  if(side.lengthSq()<1e-10)side=new T.Vector3(1,0,0).addScaledVector(tangent,-tangent.x);
  if(side.lengthSq()<1e-10)throw Error('Degenerate ribbon section: guide, tangent, and normal cannot define a transverse axis');
  side.normalize();
  if(want.lengthSq()>1e-10){want.normalize();if(want.dot(side)<0)want.negate();side.lerp(want,.24).normalize();}
  let n=side.clone().cross(tangent).normalize();
  if(![tangent,side,n,center].every(v=>v.toArray().every(Number.isFinite))||[tangent,side,n].some(v=>Math.abs(v.lengthSq()-1)>1e-6))throw Error('Degenerate or nonfinite ribbon section');
  if(!previous&&n.dot(d)<0){side.negate();n.negate();}
  previous=side.clone();
  sections.push({center,tangent,side,n,w:width,h:Math.min(depth,width*.55)});
 }
 // A tube radius greater than the bend's local radius necessarily folds.
 // Conservatively crop the authored transverse extent only in high-curvature
 // stations; neighboring wider strands retain their profile.
 for(let i=0;i<sections.length;i++){
  const a=sections[Math.max(0,i-1)],b=sections[Math.min(sections.length-1,i+1)],s=sections[i];
  const ds=a.center.distanceTo(s.center)+b.center.distanceTo(s.center),angle=Math.acos(Math.max(-1,Math.min(1,a.tangent.dot(b.tangent))));
  if(angle>1e-5&&ds>0){const limit=Math.max(.00015,.50*ds/angle);s.w=Math.min(s.w,limit);s.h=Math.min(s.h,limit*.85);}
 }
 // Returning free tips can approach an earlier, distant part of the same
 // curve. Limit a nonlocal pair by its centerline distance as well. This is
 // only an initial shape constraint: the real exported mesh still needs
 // a strict intersection gate.
 const arclen=[0];for(let i=1;i<sections.length;i++)arclen.push(arclen[i-1]+sections[i].center.distanceTo(sections[i-1].center));
 for(let i=0;i<sections.length;i++)for(let j=i+3;j<sections.length;j++){
  const a=sections[i],b=sections[j],radius=Math.max(a.w,a.h)+Math.max(b.w,b.h),d=a.center.distanceTo(b.center),travel=arclen[j]-arclen[i];
  if(travel>Math.max(.012,2.1*radius)&&d<1.10*radius){
   const r=Math.max(.00013,.44*d);a.w=Math.min(a.w,r);a.h=Math.min(a.h,r);b.w=Math.min(b.w,r);b.h=Math.min(b.h,r);
  }
 }
 // Further separating-plane check on all section pairs, including
 // adjacent sections around a tight hook. Only transverse axes projecting
 // along the center-connector direction contribute a separating extent.
 // This catches close, splayed rings missed by arc-distance-only checks,
 // while a straight wide ribbon has zero projected extent in that axis.
 for(let pass=0;pass<2;pass++)for(let i=0;i<sections.length;i++)for(let j=i+1;j<sections.length;j++){
  const a=sections[i],b=sections[j],dir=b.center.clone().sub(a.center),d=dir.length();
  if(d<1e-8)throw Error('Coincident ribbon centerline samples');
  dir.multiplyScalar(1/d);
  const extent=s=>Math.hypot(s.w*s.side.dot(dir),s.h*s.n.dot(dir)),ea=extent(a),eb=extent(b),total=ea+eb;
  if(total>.76*d){const gain=.76*d/Math.max(1e-9,total);if(ea>1e-7){a.w*=gain;a.h*=gain}if(eb>1e-7){b.w*=gain;b.h*=gain}}
 }
 return sections;
}
function buildSweep(rows,normal,{depth=.024,samples=56,around=22}={}){
 const triplet=p=>Array.isArray(p)&&p.length===3&&p.every(Number.isFinite);
 if(!Array.isArray(rows)||rows.length<3||!rows.every(q=>Array.isArray(q)&&q.length===2&&q.every(triplet))||
    !triplet(normal)||V(normal).lengthSq()<1e-12||!Number.isInteger(samples)||samples<12||!Number.isInteger(around)||around<8||!Number.isFinite(depth)||depth<=0)throw Error('Invalid ribbon guides');
 const ss=sampleGuides(rows,normal,depth,samples),pos=[],uv=[],faces=[],idx=[];
 const point=(s,theta,offset=0)=>s.center.clone().addScaledVector(s.side,(s.w+offset)*Math.cos(theta)).addScaledVector(s.n,(s.h+offset)*Math.sin(theta));
 for(let i=0;i<ss.length;i++)for(let j=0;j<around;j++){pos.push(...point(ss[i],j/around*Math.PI*2).toArray());uv.push(j/around,i/samples);}
 for(let i=0;i<samples;i++)for(let j=0;j<around;j++){const a=i*around+j,b=i*around+(j+1)%around,c=a+around,d=b+around;faces.push([a,b,d,c]);idx.push(a,b,c,b,d,c);}
 // Nonzero tiny endpoint radius is capped by a unique center vertex;
 // no collapsed rows, no duplicate seam vertices or free open ends.
 for(const i of [0,samples]){const pole=pos.length/3;pos.push(...ss[i].center.toArray());uv.push(.5,i/samples);for(let j=0;j<around;j++){const a=i*around+j,b=i*around+(j+1)%around;const face=i===0?[pole,b,a]:[pole,a,b];faces.push(face);idx.push(...face);}}
 const a=new T.Vector3().fromArray(pos,idx[0]*3),b=new T.Vector3().fromArray(pos,idx[1]*3),c=new T.Vector3().fromArray(pos,idx[2]*3);
 if(b.sub(a).cross(c.sub(a)).dot(a.sub(ss[0].center))<0){for(let i=0;i<idx.length;i+=3)[idx[i+1],idx[i+2]]=[idx[i+2],idx[i+1]];for(const f of faces)f.reverse();}
 return {ss,pos,uv,faces,idx,point};
}
/** Real authored longitudinal quads, triangle caps, indexed UVs and the
 * corresponding triangular export mesh are derived from the same section data. */
export function sweptRibbonData(rows,normal,options={}){
 const {ss,pos,uv,faces,idx}=buildSweep(rows,normal,options);
 return {vertices:Array.from({length:pos.length/3},(_,i)=>pos.slice(i*3,i*3+3)),faces,indices:idx,uv,
   sections:ss.map(s=>({center:s.center.toArray(),tangent:s.tangent.toArray(),side:s.side.toArray(),normal:s.n.toArray(),halfWidth:s.w,halfThickness:s.h}))};
}
export function sweptRibbon(label,rows,normal,mat,{depth=.024,ink,edge='left',samples=56,around=22}={}){
 const {ss,pos,uv,idx,point}=buildSweep(rows,normal,{depth,samples,around});
 const g=new T.BufferGeometry();g.setAttribute('position',new T.Float32BufferAttribute(pos,3));g.setAttribute('uv',new T.Float32BufferAttribute(uv,2));g.setIndex(idx);g.computeVertexNormals();g.normalizeNormals();
 const group=new T.Group();group.name=label;const m=new T.Mesh(g,mat);m.name=label+' solid';group.add(m);
 if(ink){
  const pp=[],ii=[];const theta=edge==='left'?Math.PI-.18:.18;
  for(let i=1;i<samples;i++){
   const w=.03*Math.sin(Math.PI*i/samples)**.65,offset=Math.min(.0007,ss[i].h*.35);
   pp.push(...point(ss[i],theta-w,offset).toArray(),...point(ss[i],theta+w,offset).toArray());
   if(i>1){const a=(i-2)*2;ii.push(a,a+1,a+2,a+1,a+3,a+2);}
  }
  const inkG=new T.BufferGeometry();inkG.setAttribute('position',new T.Float32BufferAttribute(pp,3));inkG.setIndex(ii);inkG.computeVertexNormals();const stroke=new T.Mesh(inkG,ink);stroke.name=label+' parting ink';group.add(stroke);
 }
 return group;
}

// Opt-in authored centreline and flat-backed section. This deliberately does
// not change the established sweptRibbonData or its role-specific profiles.
// Three.js' existing MIT-licensed curve/vector primitives are used; no role art.
const lockTriplet=p=>Array.isArray(p)&&p.length===3&&Array.from(p).every(Number.isFinite);
const lockError=why=>{throw new Error('Invalid tapered lock: '+why)};
const lockUnit=(v,why)=>{const l=v.length();if(!Number.isFinite(l)||l<=0)lockError(why);return v.multiplyScalar(1/l)};
const finiteVec=v=>v.toArray().every(Number.isFinite);
function lockGuide(guide){
 if(!guide||typeof guide!=='object')lockError('guide');
 if(guide.kind==='cubic-bezier'){
  const raw=guide.segments;if(!Array.isArray(raw)||raw.length<1||raw.length>32||!Array.from(raw).every(x=>Array.isArray(x)&&x.length===4&&Array.from(x).every(lockTriplet)))lockError('need 1–32 cubic four-point segments');
  const q=raw.map(s=>s.map(V));
  const curves=q.map(s=>new T.CubicBezierCurve3(...s));
  for(let i=0;i<q.length;i++){
   const [a,b,c,d]=q[i],out=lockUnit(b.clone().sub(a),'zero root handle'),end=lockUnit(d.clone().sub(c),'zero end handle');
   if(a.distanceTo(d)<=0)lockError('coincident cubic segment anchors');
   if(i){const prior=q[i-1],previous=lockUnit(prior[3].clone().sub(prior[2]),'zero prior end handle');
    if(!prior[3].equals(a)||previous.dot(out)<.99999)lockError('cubic joins must share the identical anchor and aligned forward tangents');
   }
   if(!finiteVec(out)||!finiteVec(end))lockError('nonfinite cubic tangent');
  }
  const at=t=>{const x=t*q.length,i=Math.min(q.length-1,Math.floor(x)),v=x-i,[a,b,c,d]=q[i],u=1-v;
   const derivative=b.clone().sub(a).multiplyScalar(3*u*u).addScaledVector(c.clone().sub(b),6*u*v).addScaledVector(d.clone().sub(c),3*v*v);
   return {center:curves[i].getPoint(v),tangent:lockUnit(derivative,'zero interior cubic tangent')};};
  return {at,segments:q.length};
 }
 if(!['uniform-catmull-rom','centripetal-catmull-rom'].includes(guide.kind))lockError('unknown curve kind');
 const raw=guide.points;if(!Array.isArray(raw)||raw.length<3||raw.length>33||!Array.from(raw).every(lockTriplet))lockError('need 3–33 Catmull-Rom anchors');
 const q=raw.map(V);if(q.some((p,i)=>i&&p.equals(q[i-1])))lockError('coincident spline anchors');
 const c=new T.CatmullRomCurve3(q,false,guide.kind==='uniform-catmull-rom'?'catmullrom':'centripetal',.5);
 return {segments:q.length-1,at:t=>({center:c.getPoint(t),tangent:lockUnit(c.getTangent(t),'zero spline tangent')})};
}
// Use the same dense, segment-aware arc-length lookup for every guide family.
// Equal arc stations are approximate, not a mathematically exact inversion.
function lockStations(guide,samples){
 if(!Number.isInteger(samples)||samples<4||samples>256)lockError('samples must be an integer in [4,256]');
 const {at,segments}=lockGuide(guide),steps=segments*256,arc=[0];let prev=null,previousTangent=null,minDenseTangentDot=1;
 for(let i=0;i<=steps;i++){
  const {center,tangent}=at(i/steps);if(!finiteVec(center)||!finiteVec(tangent))lockError('nonfinite path');
  if(prev){const dist=center.distanceTo(prev);if(!Number.isFinite(dist)||dist<=0)lockError('stationary or unrepresentable guide segment');arc.push(arc.at(-1)+dist);}
  if(previousTangent)minDenseTangentDot=Math.min(minDenseTangentDot,previousTangent.dot(tangent));
  prev=center;previousTangent=tangent;
 }
 const length=arc.at(-1);if(!Number.isFinite(length)||length<=0)lockError('zero or overflowing arc length');
 const stations=[];
 for(let i=0;i<=samples;i++){
  const u=i/samples,want=u*length;let lo=0,hi=steps;
  while(hi-lo>1){const mid=(lo+hi)>>1;if(arc[mid]<want)lo=mid;else hi=mid;}
  const t=i===0?0:i===samples?1:(lo+(want-arc[lo])/(arc[hi]-arc[lo]))/steps;
  const {center,tangent}=at(t);stations.push({u,t,center,tangent});
 }
 return {length,stations,minDenseTangentDot};
}
/** Role-free centreline diagnostic, without any section or frame assumptions. */
export function sampleTaperedLockGuide(guide,samples=24){
 const r=lockStations(guide,samples);return {arcLength:r.length,minDenseTangentDot:r.minDenseTangentDot,stations:r.stations.map(s=>({u:s.u,parameter:s.t,center:s.center.toArray(),tangent:s.tangent.toArray()}))};
}
function validateLockProfile(profile){
 if(!Array.isArray(profile)||profile.length<2||profile.length>64||!Array.from(profile).every(lockTriplet))lockError('profile rows are [normalized arc,halfWidth,totalThickness]');
 if(profile[0][0]!==0||profile.at(-1)[0]!==1||profile.at(-1)[1]!==0||profile.at(-1)[2]!==0)lockError('profile must start at 0 and finish at [1,0,0]');
 for(let i=0;i<profile.length-1;i++){const [u,w,h]=profile[i];if(u<0||u>=1||w<=0||h<=0||h>w||i&&u<=profile[i-1][0])lockError('positive thin sections, increasing stations, thickness <= halfWidth');}
 return profile;
}
function lockProfileAt(p,u){let i=0;while(i+1<p.length-1&&p[i+1][0]<u)i++;const a=p[i],b=p[i+1],v=(u-a[0])/(b[0]-a[0]);return [lerp(a[1],b[1],v),lerp(a[2],b[2],v)];}
function lockFrames(stations,hint,frame){
 let prior=null;const outward=lockUnit(V(hint),'zero frame hint');
 return stations.map(s=>{
  const t=s.tangent;
  if(prior&&prior.tangent.dot(t)<-0.99999)lockError('antipodal tangent jump has no unique minimal rotation');
  let n;
  if(prior&&frame==='rmf')n=prior.normal.clone().applyQuaternion(new T.Quaternion().setFromUnitVectors(prior.tangent,t));
  else n=outward.clone();
  n.addScaledVector(t,-n.dot(t));
  if(n.lengthSq()<1e-12)lockError('normal hint parallel to tangent');
  n.normalize();let side=lockUnit(t.clone().cross(n),'undefined section side');n=lockUnit(side.clone().cross(t),'undefined section normal');
  if(prior&&frame==='fixed-normal'&&n.dot(prior.normal)<0)lockError('fixed-normal frame flips sign');
  if(![t,n,side].every(finiteVec))lockError('nonfinite section frame');
  prior={...s,side,normal:n};return prior;
 });
}
/** Compatibility frames for a parameter-sampled elliptical strip. Reuse
 * the validated centripetal guide, dense reversal guard and the same RMF
 * as taperedLock; keep legacy global-X as the initial side where defined.
 * Two distinct endpoints imply a straight guide. A parallel hint selects
 * the least aligned coordinate axis once, not on every row. */
export function legacyStrandFrames(path,samples=32){
 if(!Array.isArray(path)||path.length<2||path.length>33||!Array.from(path).every(lockTriplet))lockError('legacy strand path requires 2–33 finite XYZ anchors');
 if(!Number.isInteger(samples)||samples<4||samples>256)lockError('samples must be an integer in [4,256]');
 if(new Set(path.map(p=>p.join(','))).size!==path.length)lockError('coincident legacy strand anchors');
 const points=path.length===2?[path[0],V(path[0]).lerp(V(path[1]),.5).toArray(),path[1]]:path;
 const guide={kind:'centripetal-catmull-rom',points},dense=lockStations(guide,samples);
 if(dense.minDenseTangentDot<0)lockError('abrupt dense guide tangent reversal; correct anchors before lofting');
 const {at}=lockGuide(guide),stations=Array.from({length:samples+1},(_,i)=>({u:i/samples,t:i/samples,...at(i/samples)})),t=stations[0].tangent;
 let side=new T.Vector3(1,0,0);side.addScaledVector(t,-side.dot(t));
 if(side.lengthSq()<1e-12){const axes=[new T.Vector3(1,0,0),new T.Vector3(0,1,0),new T.Vector3(0,0,1)].sort((a,b)=>Math.abs(a.dot(t))-Math.abs(b.dot(t)));side=axes[0];side.addScaledVector(t,-side.dot(t));}
 side=lockUnit(side,'undefined legacy strand initial side');
 const hint=side.clone().cross(t).normalize().toArray();
 return {length:dense.length,sections:lockFrames(stations,hint,'rmf')};
}
function lockSection(s,j,arch,back,shape){
 const {halfWidth:w,thickness:h}=s;
 if(shape==='ellipse'){
  // Sample each quadrant including its axis endpoint so the actual polygon
  // reaches the authored width AND total thickness at the same ring budget.
  const count=arch+back,base=Math.floor(count/4),extra=count%4;let k=j,quadrant=0,steps=base+(quadrant<extra?1:0);
  while(k>=steps){k-=steps;quadrant++;steps=base+(quadrant<extra?1:0)}
  const angle=Math.PI-(quadrant+k/steps)*Math.PI/2;return [w*Math.cos(angle),h*.5*Math.sin(angle)];
 }
 if(j<=arch){const x=-1+2*j/arch;return [w*x,h*(1-x*x)];}
 return [w*(1-2*(j-arch)/back),0]; // the back is an exact flat chord
}
/** One closed strip with actual authored quads, a root cap and one true 3-D
 * apex. Same mesh construction for all guide types, no width clipping or
 * per-view adjustment. Local orientation checks reject invalid folds; an
 * independent strict whole-solid and assembly contact gate is still required. */
export function taperedLockData(guide,normalHint,{profile,samples=24,archSteps=8,backSteps=2,section='crescent',frame='rmf'}={}){
 if(!lockTriplet(normalHint)||!['crescent','ellipse'].includes(section)||!['rmf','fixed-normal'].includes(frame)||
    !Number.isInteger(archSteps)||archSteps<4||archSteps>32||archSteps%2!==0||!Number.isInteger(backSteps)||backSteps<1||backSteps>16)lockError('section/frame/resolution');
 validateLockProfile(profile);
 const {stations,length,minDenseTangentDot}=lockStations(guide,samples);
 // Do not let coarse mesh stations skip a near-cusp/abrupt reversal in the
 // dense centre guide. A continuous tight turn may still require more rows.
 if(minDenseTangentDot<0)lockError('abrupt dense guide tangent reversal; correct handles or resample before lofting');
 const ss=lockFrames(stations,normalHint,frame).map(s=>{const [halfWidth,thickness]=lockProfileAt(profile,s.u);return {...s,halfWidth,thickness};});
 const around=archSteps+backSteps,vertices=[],indices=[],faces=[],uv=[],check=[];
 // No final collapsed ring, duplicate seam, or independent tip cap disc.
 const push=(p,u,v)=>{const q=p.toArray().map(Math.fround);if(!q.every(Number.isFinite))lockError('Float32 vertex overflow');vertices.push(q);uv.push(u,v);return vertices.length-1;};
 for(let i=0;i<samples;i++)for(let j=0;j<around;j++){
  const s=ss[i],[x,z]=lockSection(s,j,archSteps,backSteps,section);
  push(s.center.clone().addScaledVector(s.side,x).addScaledVector(s.normal,z),j/around,s.u);
 }
 const inside=s=>s.center.clone().addScaledVector(s.normal,section==='crescent'?s.thickness*.25:0);
 const rootIndex=push(inside(ss[0]),.5,0),tipIndex=push(ss.at(-1).center,.5,1);
 const tri=(a,b,c,center,direction=null)=>{indices.push(a,b,c);check.push({center,direction});};
 for(let i=0;i<samples-1;i++)for(let j=0;j<around;j++){
  const a=i*around+j,b=i*around+(j+1)%around,c=a+around,d=b+around,center=inside(ss[i]).lerp(inside(ss[i+1]),.5);
  faces.push([a,b,d,c]);tri(a,b,c,center);tri(b,d,c,center);
 }
 for(let j=0;j<around;j++){
  const a=j,b=(j+1)%around;faces.push([rootIndex,b,a]);tri(rootIndex,b,a,inside(ss[0]),ss[0].tangent.clone().negate());
  const c=(samples-1)*around+j,d=(samples-1)*around+(j+1)%around;
  faces.push([c,d,tipIndex]);tri(c,d,tipIndex,inside(ss[samples-1]).lerp(inside(ss.at(-1)),1/3));
 }
 // Validate the actual Float32 mesh, not the unrounded parametric ideal.
 if(new Set(vertices.map(v=>v.join(','))).size!==vertices.length)lockError('coincident Float32 mesh vertices');
 const verts=vertices.map(V);let minArea=Infinity,minNormalDot=Infinity,volume6=0;
 for(let i=0;i<check.length;i++){
  const [a,b,c]=indices.slice(3*i,3*i+3).map(k=>verts[k]);const cross=b.clone().sub(a).cross(c.clone().sub(a)),area=cross.length()*.5;
  if(!Number.isFinite(area)||area<=Math.max(Number.MIN_VALUE,length*length*1e-12))lockError('degenerate or unrepresentably thin actual triangle');
  const {center,direction}=check[i];let hint=direction??a.clone().add(b).add(c).divideScalar(3).sub(center);
  const nd=lockUnit(cross,'zero triangle').dot(lockUnit(hint,'zero expected outward direction'));
  if(!Number.isFinite(nd)||nd<=1e-7)lockError('actual facet folds against section orientation');
  minArea=Math.min(minArea,area);minNormalDot=Math.min(minNormalDot,nd);
  const origin=ss[0].center;volume6+=a.clone().sub(origin).dot(b.clone().sub(origin).cross(c.clone().sub(origin)));
 }
 if(!Number.isFinite(volume6)||volume6<=0)lockError('actual solid has nonpositive signed volume');
 return {vertices,faces,indices,uv,tipIndex,rootIndex,ringVertices:around,ringCount:samples,arcLength:length,
  section,frame,sections:ss.map(s=>({u:s.u,center:s.center.toArray(),tangent:s.tangent.toArray(),side:s.side.toArray(),normal:s.normal.toArray(),halfWidth:s.halfWidth,thickness:s.thickness})),
  diagnostics:{minTriangleArea:minArea,minOutwardDot:minNormalDot,signedVolume:volume6/6,minDenseTangentDot}};
}
export function taperedLock(label,guide,normalHint,material,options={}){
 const d=taperedLockData(guide,normalHint,options),g=new T.BufferGeometry();g.setAttribute('position',new T.Float32BufferAttribute(d.vertices.flat(),3));g.setAttribute('uv',new T.Float32BufferAttribute(d.uv,2));g.setIndex(d.indices);g.computeVertexNormals();g.normalizeNormals();g.computeBoundingSphere();
 const mesh=new T.Mesh(g,material);mesh.name=label;return mesh;
}
