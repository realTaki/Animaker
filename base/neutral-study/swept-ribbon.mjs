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
