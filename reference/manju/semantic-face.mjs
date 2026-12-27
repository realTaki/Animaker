import * as T from 'three';
import {makeAuthoredHead} from './authored-head.mjs';
import {isManjuAuthoringProfile} from './role-profile.mjs';
import dense from './head-neck-dense.json' with {type:'json'};
import semanticLow from './head-semantic-low.json' with {type:'json'};
import {SEMANTIC_NEUTRAL_POSITIONS} from './head-semantic-positions.mjs';
import {subdivideMesh} from '../../base/neutral-study/subdivide-quad.mjs';
import {insertRingPatch,compactMesh,subdivisionLabels,topologyReport} from '../../base/neutral-study/semantic-patch.mjs';
import {makeExplicitBust,explicitGeometry} from './direct-mesh.mjs';
import {closeSurfaceVolume} from '../../base/neutral-study/closed-volume.mjs';
import {projectedSampler} from '../../base/neutral-study/projected-anchor.mjs';
import {manjuEyeProfile} from './eye-profile.mjs';
import {sculptBust} from './face-sculpt.mjs';
import {applyNeckTone} from './neck-tone.mjs';
import {applyJawInk} from './jaw-rim-ink.mjs';
import {refineEyeInk} from './eye-ink-sculpt.mjs';
import {earLobePoint,addConformalEarInk} from './ear-detail-sculpt.mjs';
const mix=(a,b,t)=>a+(b-a)*t,sat=v=>Math.max(0,Math.min(1,v));
const oldGeom=explicitGeometry(dense,2,'dense'),oldP=oldGeom.attributes.position.array,oldL1=subdivideMesh(dense),oldL2=subdivideMesh(oldL1);
const labels=oldL1.vertices.map((_,i)=>String(i)),accepted=new Map(subdivisionLabels({...oldL1,labels}).map((k,i)=>[k,Array.from(oldP.slice(i*3,i*3+3))]));
const skin=projectedSampler(oldGeom);
const sideSkin={[-1]:projectedSampler(oldGeom,[2,1,0],-1),[1]:projectedSampler(oldGeom,[2,1,0],1)};
const eyeShape={center:[.192,.35],...manjuEyeProfile()};
function polarIntersection(c,a,poly){
 const d=[Math.cos(a),Math.sin(a)],cross=(a,b)=>a[0]*b[1]-a[1]*b[0];let best=Infinity;
 for(let i=0;i<poly.length;i++){
  const p=poly[i],q=poly[(i+1)%poly.length],v=[q[0]-p[0],q[1]-p[1]],w=[p[0]-c[0],p[1]-c[1]],den=cross(d,v);
  if(Math.abs(den)<1e-10)continue;const t=cross(w,v)/den,u=cross(w,d)/den;if(t>=0&&u>=-1e-7&&u<=1+1e-7)best=Math.min(best,t)
 }
 if(!Number.isFinite(best))throw Error('No closed eyelid intersection');
 return [c[0]+best*d[0],c[1]+best*d[1]]
}
const lidPolys={};
function lidPolyFor(style){
 if(lidPolys[style])return lidPolys[style];const e=manjuEyeProfile(style),poly=[];
 for(let i=0;i<=80;i++){const u=i/80;poly.push([mix(e.inner,e.outer,u),mix(e.innerY,e.outerY,u)+e.upper*Math.sin(Math.PI*u)**.57])}
 for(let i=79;i>0;i--){const u=i/80;poly.push([mix(e.inner,e.outer,u),mix(e.innerY,e.outerY,u)-e.lower*Math.sin(Math.PI*u)**.73])}
 return lidPolys[style]=poly;
}
const l1FaceKeys=oldL1.faces.map(f=>f.map(i=>String(i)).sort().join('|'));
function eyeSelection(side){
 const set=new Set();
 // Exact first-level rectangular cage region; not a threshold of irregular
 // projected pixels. 63 actual quads and 32 boundary vertices per orbit.
 for(let row=8;row<12;row++)for(let col=0;col<24;col++){
  const C=[[.25,.25],[.75,.25],[.75,.75],[.25,.75]];
  C.forEach(([dx,dy],j)=>{const u=side>0?col+dx:24-col-dx,v=row+dy;if(u>.5&&u<5&&v>8&&v<11.5)set.add(l1FaceKeys[(row*24+col)*4+j])});
 }
 return set;
}
function ringsForEye(boundary,side,open=1,eyeStyle='default'){
 const lidPoly=lidPolyFor(eyeStyle);
 const base=u=>mix(eyeShape.innerY,eyeShape.outerY,u),centerX=eyeShape.center[0],neutralC=[centerX,base((centerX-eyeShape.inner)/(eyeShape.outer-eyeShape.inner))-.018],c=[centerX,base((centerX-eyeShape.inner)/(eyeShape.outer-eyeShape.inner))-.018*open];
 return [1,2,3,4].map(r=>boundary.map(v=>{
  let x=side*v[0],y=v[1],a=Math.atan2(y-neutralC[1],x-neutralC[0]),p=polarIntersection(neutralC,a,lidPoly);const b=base((p[0]-eyeShape.inner)/(eyeShape.outer-eyeShape.inner));p[1]=b+(p[1]-b)*open;
  // Outer socket, crease, actual eyelid rim, inner return. The visible
  // innermost loop is a physical open hole, preserving full eye geometry.
  const t=[0,.44,.81,1,1][r],scale=[0,1,1.05,1.015,.97][r];
  const ex=c[0]+(p[0]-c[0])*scale,ey=c[1]+(p[1]-c[1])*scale;
  const px=side*mix(x,ex,t),py=mix(y,ey,t),z=skin(px,py);
  if(z===null)throw Error('Eye ring outside actual head skin');
  return [px,py,z+[0,-.002,.002,.004,-.017][r]]
 }));
}
function rolePatchSelection(pred){
 const set=new Set();for(let row=0;row<17;row++)for(let col=0;col<24;col++){
  const C=[[.25,.25],[.75,.25],[.75,.75],[.25,.75]];
  C.forEach(([dx,dy],j)=>{if(pred(col+dx,row+dy))set.add(l1FaceKeys[(row*24+col)*4+j])});
 }return set;
}
function findPatch(m,ids){const sel=[];m.faces.forEach((f,i)=>{if(ids.has(f.map(j=>m.labels[j]).sort().join('|')))sel.push(i)});return sel}
function mouthRings(boundary,open=1){
 const c=[.0035,.128],poly=[];
 // A narrow small anime mouth, not a projected human-lip model. Opening
 // height is a semantic control; the upper/lower lip ring is physical.
 for(let i=0;i<80;i++){let a=2*Math.PI*i/80;poly.push([c[0]+.039*Math.cos(a),c[1]+(.0049*open)*Math.sin(a)+.002*Math.cos(a)**2])}
 return [1,2,3,4].map(r=>boundary.map(v=>{
  let a=Math.atan2(v[1]-c[1],v[0]-c[0]),p=polarIntersection(c,a,poly),t=[0,.45,.83,1,1][r],scale=[0,1,1.20,1,.95][r];
  let x=mix(v[0],c[0]+(p[0]-c[0])*scale,t),y=mix(v[1],c[1]+(p[1]-c[1])*scale,t);
  const z=skin(x,y);if(z===null)throw Error('Mouth outside skin');return [x,y,z+[0,-.001,.0015,.003,-.016][r]]
 }))
}
let earBoundaryCache;const eyeCollisionCache={};
function earTargetCurves(eyeStyle='default'){
 if(earBoundaryCache&&eyeCollisionCache[eyeStyle])return earBoundaryCache;
 // Reuse *our own* previously reviewed physical pinna silhouette as a local
 // 3D target, rather than enlarging the whole side of the head. This does
 // not retrieve any old geometry at runtime based on viewing angle.
 const root=makeExplicitBust('dense',{clothes:false,eyeStyle});root.updateMatrixWorld(true);earBoundaryCache??={};eyeCollisionCache[eyeStyle]={};
 for(const [side,label] of [[-1,'left'],[1,'right']]){
  eyeCollisionCache[eyeStyle][side]=root.children.filter(q=>new RegExp('^'+label+' (sclera|iris rim|red iris pigment|pupil|lower catchlight)$').test(q.name)).map(q=>projectedSampler(q.geometry))
 }
 for(const side of [-1,1]){
  if(earBoundaryCache[side])continue;
  const o=root.children.find(q=>q.name==='sloped ear pinna '+side),p=o.geometry.attributes.position;const points=[];
  for(let i=p.count-76;i<p.count-1;i++)points.push(new T.Vector3().fromBufferAttribute(p,i).applyMatrix4(o.matrixWorld).toArray());
  earBoundaryCache[side]={points,c:[-.048,.312]};
 }
 return earBoundaryCache;
}
function earTarget(side,angle){
 const d=[Math.cos(angle),Math.sin(angle)],cross=(a,b)=>a[0]*b[1]-a[1]*b[0],{points:P,c}=earTargetCurves()[side];let best=Infinity,p=null;
 for(let i=0;i<P.length;i++){
  const A=P[i],B=P[(i+1)%P.length],v=[B[2]-A[2],B[1]-A[1]],w=[A[2]-c[0],A[1]-c[1]],den=cross(d,v);
  if(Math.abs(den)<1e-9)continue;const t=cross(w,v)/den,u=cross(w,d)/den;
  if(t>=0&&u>=-1e-6&&u<=1+1e-6&&t<best){best=t;p=A.map((x,i)=>mix(x,B[i],u))}
 }
 if(p===null)throw Error('No ear boundary ray intersection');return p;
}
function earRings(boundary,side,earOffset=[0,0],earFork=0,earRetopo=false){
 const [dz,dy]=earOffset,cy=.312+dy,cz=-.048+dz;
 return [1,2,3,4,5].map(r=>boundary.map(v=>{
  const a=Math.atan2(v[1]-cy,v[2]-cz),u=Math.sin(a),b=Math.cos(a),target=earTarget(side,a);target[1]+=dy;target[2]+=dz;
  const scale=[0,1.06,1,.78,.44,.19][r],t=[0,.66,1,1,1,1][r];
  const repair=earOffset.some(x=>x!==0);
  // The connected annulus's first ring must lie inside its actual root
  // disk in the side anatomical plane. A longer lobe is allowed only as
  // a physically outboard overhang; otherwise its neighboring triangles
  // can cross the unmodified cheek/neck surface (strict QA finding).
  const rb=Math.hypot(v[2]-cz,v[1]-cy),rt=Math.hypot(target[2]-cz,target[1]-cy);
  const fitScale=earRetopo?Math.min(1,.82*rb/Math.max(rt,1e-8)):1;
  const rootScale=earRetopo?scale*fitScale:repair&&r===1?Math.min(scale,.70*rb/Math.max(rt,1e-8)):scale;
  const pz=cz+rootScale*(target[2]-cz),py=cy+rootScale*(target[1]-cy);
  const z=mix(v[2],pz,t),y=mix(v[1],py,t),sx=sideSkin[side](z,y);
  if(sx===null)throw Error('Ear root outside side surface');
  const absx=Math.abs(sx),old=Math.abs(target[0]),fork=.017*Math.exp(-((a-2.25)**2)/.15)+.010*Math.exp(-((a+1.72)**2)/.14)+earFork*.019*Math.exp(-((a+.65)**2)/.12);
  const overhang=repair&&!earRetopo?Math.max(0,rt-rb):0;
  const X=r===1?absx+(earRetopo?.007:repair?.009:.004):r===2?Math.max(absx+.005+(repair&&!earRetopo?.017+overhang*.65:0),old):r===3?Math.max(absx+.019,old+.008):r===4?Math.max(absx+.012,old-.043)+fork:absx+.006;
  return [side*X,y,z]
 }));
}

export function buildOrbitalGeometry({withMouth=false,withEars=false,mouthOpen=1,eyeOpen=1,earOffset=[0,0],earFork=0,earRetopo=false,earLobeStudy=false,eyeStyle='default'}={}){
 // The original L1 is an editable cage. Use its actual accepted L2 surviving
 // vertex positions to prevent coarse prior mismatch while re-topologizing.
 let m={vertices:oldL1.vertices.map((_,i)=>Array.from(oldP.slice(i*3,i*3+3))),faces:oldL1.faces.map(f=>f.slice()),labels:labels.slice()};
 for(const side of [1,-1]){
  const ids=eyeSelection(side),sel=[];m.faces.forEach((f,i)=>{if(ids.has(f.map(j=>m.labels[j]).sort().join('|')))sel.push(i)});
  if(sel.length!==63)throw Error('Unexpected orbital patch topology '+sel.length);
  m=insertRingPatch(m,sel,'eye'+side,b=>ringsForEye(b,side,eyeOpen,eyeStyle));
 }
 if(withMouth){
  const sel=findPatch(m,rolePatchSelection((u,v)=>Math.min(u,24-u)<1.5&&v>7&&v<8));
  if(sel.length!==12)throw Error('Unexpected mouth patch face count '+sel.length);
  m=insertRingPatch(m,sel,'mouth',b=>mouthRings(b,mouthOpen));
 }
 if(withEars)for(const side of [-1,1]){
  const sel=findPatch(m,rolePatchSelection((u,v)=>{let x=side>0?u:24-u;return earRetopo?x>5&&x<8.5&&v>7.5&&v<11.5:x>5.5&&x<8&&v>8&&v<11.5}));
  if(sel.length!==(earRetopo?56:35))throw Error('Unexpected ear patch face count '+sel.length);
  const [dz,dy]=earOffset,c=sideSkin[side](-.050+dz,.311+dy)+side*.008;
  m=insertRingPatch(m,sel,'ear'+side,b=>earRings(b,side,earOffset,earFork,earRetopo),{cap:[c,.311+dy,-.050+dz]});
 }
 m=compactMesh(m);let lowReport=topologyReport(m);
 if(lowReport.components!==1||lowReport.nonManifold||lowReport.misoriented||lowReport.boundaryLoops.length!==(withMouth?4:3))throw Error('Invalid semantic cage');
 let hi=subdivideMesh(m),keys=subdivisionLabels(m);let restored=0;
 // Untouched slots carry exact formerly accepted authored XYZ, including
 // the entire jaw/neck silhouette. Local new loop vertices stay newly
 // subdivided. Retopology therefore does not resample the whole head.
 hi.vertices=hi.vertices.map((p,i)=>{if(accepted.has(keys[i])){restored++;return accepted.get(keys[i]).slice()}return p});
 hi.labels=keys;
 // Pose-only local collision solve against the existing fixed volumetric
 // eyes. As the lid closes, push just the physical skin covering the eye
 // forward enough to avoid iris breakthrough. No viewing angle enters.
 if(eyeOpen<1){
  earTargetCurves(eyeStyle);
  for(let i=0;i<hi.vertices.length;i++){
   const k=keys[i],hit=/eye(-?1)\/ring[012]/.exec(k);if(!hit||/eye-?1\/ring3/.test(k))continue;
   const side=Number(hit[1]),p=hi.vertices[i],hits=eyeCollisionCache[eyeStyle][side].map(fn=>fn(p[0],p[1])).filter(x=>x!==null);
   if(hits.length)p[2]=Math.max(p[2],Math.max(...hits)-.006+.008);
  }
 }
 if(earLobeStudy){m.vertices=m.vertices.map((p,i)=>earLobePoint(p,m.labels[i],earLobeStudy));hi.vertices=hi.vertices.map((p,i)=>earLobePoint(p,hi.labels[i],earLobeStudy))}
 let report=topologyReport(hi);
 if(report.components!==1||report.nonManifold||report.misoriented||report.boundaryLoops.length!==(withMouth?4:3))throw Error('Invalid subdivided orbital mesh');
 return {low:m,high:hi,lowReport,report,restored};
}
let neutralAsset,generatedNeutral;
function explicitSemanticNeutral(){
 if(neutralAsset)return neutralAsset;
 const low={vertices:semanticLow.vertices.map(p=>p.slice()),faces:semanticLow.faces.map(f=>f.slice()),labels:semanticLow.labels.slice()},high=subdivideMesh(low);
 const bytes=Uint8Array.from(atob(SEMANTIC_NEUTRAL_POSITIONS),c=>c.charCodeAt(0)),v=new DataView(bytes.buffer);
 if(bytes.length!==high.vertices.length*12)throw Error('Semantic explicit asset mismatch');
 high.labels=subdivisionLabels(low);high.vertices=high.vertices.map((_,i)=>[v.getFloat32(i*12,true),v.getFloat32(i*12+4,true),v.getFloat32(i*12+8,true)]);
 const lowReport=topologyReport(low),report=topologyReport(high);
 if(report.nonManifold||report.misoriented||report.components!==1||report.boundaryLoops.length!==4)throw Error('Invalid explicit semantic neutral');
 neutralAsset={low,high,lowReport,report,restored:6156};return neutralAsset
}
export function makeOrbitalGeometry(opts={}){
 const {withMouth=false,withEars=false,mouthOpen=1,eyeOpen=1,earOffset=[0,0],earFork=0}=opts;
 if(!withMouth||!withEars||opts.earRetopo)return buildOrbitalGeometry(opts);
 const A=explicitSemanticNeutral();if(mouthOpen===1&&eyeOpen===1&&earOffset.every(x=>x===0)&&earFork===0)return A;
 // The actual neutral cage and authored refined positions remain editable
 // asset data. Procedural pose changes are deltas on stable topology slots,
 // rather than rebuilding identity or changing geometry by viewing angle.
 generatedNeutral??=buildOrbitalGeometry({withMouth:true,withEars:true});
 const G=buildOrbitalGeometry(opts),base=generatedNeutral;
 const deform=(src,b,g)=>{
  if(src.labels.length!==b.labels.length||b.labels.length!==g.labels.length||src.labels.some((s,i)=>s!==b.labels[i]||s!==g.labels[i]))throw Error('Pose label identity mismatch');
  return {...src,vertices:src.vertices.map((p,i)=>p.map((x,k)=>x+g.vertices[i][k]-b.vertices[i][k]))}
 };
 const low=deform(A.low,base.low,G.low),high=deform(A.high,base.high,G.high);
 return {low,high,lowReport:topologyReport(low),report:topologyReport(high),restored:A.restored};
}
function vertexColor(p){
 // Keep original fixed model skin tones via nearest sampled original skin
 // color; this is static local geometry and not projected artwork.
 const [x,y,z]=p,a=Math.atan2(x,z+.025),q=Math.cos(a),ga=(x,y,a,b,s,t)=>Math.exp(-.5*(((x-a)/s)**2+((y-b)/t)**2));
 let blush=(.20*ga(Math.abs(x),y,.222,.238,.071,.048)+.25*ga(x,y,0,.246,.038,.026))*Math.max(0,q);
 let low=y<.25+.098*(1-q)?sat((.27+.089*(1-q)-y)*25):0,sh=sat(low*sat((-q+.13)*1.65)*.68+sat(-x-.25)*.18);
 const col=new T.Color(0xffe0cf).lerp(new T.Color(0xea9e9c),sat(blush+sh));
 if(y<.115)col.lerp(new T.Color(0xffe0cf).lerp(new T.Color(0xcf8a84),sat((y+.18)*9)*(.50+.45*(1-q)/2)),sat((.115-y)/.11));
 return col
}
export function meshGeometry(data){
 const g=new T.BufferGeometry(),ix=[],col=[];
 for(const f of data.faces)for(let j=1;j<f.length-1;j++)ix.push(f[0],f[j],f[j+1]);
 for(const [i,p] of data.vertices.entries()){const c=vertexColor(p),label=data.labels?.[i]||'';if(label.includes('ear')){let k=/ring([0-4])/.exec(label),level=k?Number(k[1]):4;c.lerp(new T.Color(0xdf9294),[.01,.07,.02,.36,.52][level]);}if(label.includes('mouth')&&label.includes('ring3'))c.lerp(new T.Color(0xb87577),.45);col.push(c.r,c.g,c.b)}
 g.setAttribute('position',new T.Float32BufferAttribute(data.vertices.flat(),3));g.setAttribute('color',new T.Float32BufferAttribute(col,3));g.setIndex(ix);g.computeVertexNormals();g.computeBoundingSphere();return g;
}
const neutralToneHeads=new Map();
export function makeProceduralOrbitalBust({clothes=true,withMouth=false,withEars=false,mouthOpen=1,eyeOpen=1,earOffset=[0,0],earFork=0,earRetopo=false,faceSculpt=false,eyeSculpt=false,eyeInkStudy=false,earLobeStudy=false,earInkStudy=false,cheekStudy=false,jawStudy=false,neckToneStudy=false,jawInkStudy=false}={}){
 if((neckToneStudy||jawInkStudy)&&!jawStudy)throw Error("Fixed lower-face tone/ink requires fitted mandible");
 if(jawStudy&&!cheekStudy)throw Error("Mandible refinement requires the fitted lower cheek reference");
 if((earLobeStudy||earInkStudy)&&(!withEars||!earRetopo))throw Error('Ear detail requires existing connected retopologized ear patches');
 if(earLobeStudy&&![true,'out','balanced','rim'].includes(earLobeStudy))throw Error('Unknown ear lobe study');
 if(earInkStudy&&![true,'topology'].includes(earInkStudy))throw Error('Unknown ear ink study');
 const eyeStyle=eyeSculpt==='faceted'?'faceted':'default',root=makeExplicitBust('dense',{clothes,eyeStyle});let data=makeOrbitalGeometry({withMouth,withEars,mouthOpen,eyeOpen,earOffset,earFork,earRetopo,earLobeStudy,eyeStyle});const g=meshGeometry(data.high);
 const before=root.children.find(o=>o.name==='head'),oldOutline=root.children.find(o=>o.name==='head / silhouette');
 const obj=new T.Mesh(g,new T.MeshBasicMaterial({vertexColors:true,side:T.DoubleSide}));obj.name='head';obj.userData.region='head-neck';
 // Use the actual new head geometry for the outside ink silhouette.
 // Exclude thick inner aperture returns, leaving visible shared curved
 // skin and sculpted pinna silhouette, not an invisible copy of old ears.
 const outline=g.clone(),a=outline.attributes.position,n=outline.attributes.normal;
 for(let i=0;i<a.count;i++)a.setXYZ(i,a.getX(i)+.0035*n.getX(i),a.getY(i)+.0035*n.getY(i),a.getZ(i)+.0035*n.getZ(i));
 const keep=[];
 for(const f of data.high.faces){
  if(f.some(i=>/(eye-?1|mouth)\/ring3/.test(data.high.labels[i])))continue;
  for(let j=1;j<f.length-1;j++)keep.push(f[0],f[j],f[j+1])
 }
 outline.setIndex(keep);
 const ink=new T.Mesh(outline,new T.MeshBasicMaterial({color:0x2c1c27,side:T.BackSide}));ink.name='head / silhouette';ink.userData.region='head-neck';

 root.remove(before,oldOutline);root.add(obj,ink);
 // Recess the actual eye surfaces as one physical assembly along the
 // anatomical depth axis. Their pigment and eyelashes remain fixed.
 for(const o of root.children)if(/^(left|right) (sclera|iris rim|red iris pigment|pupil|lower catchlight)$/.test(o.name)){
   const p=o.geometry.attributes.position;for(let i=0;i<p.count;i++)p.setZ(i,p.getZ(i)-.006);p.needsUpdate=true;o.geometry.computeVertexNormals();o.geometry.computeBoundingSphere();
   if(eyeOpen<1)o.position.z-=.009*(1-eyeOpen);
   if(o.name.endsWith('sclera')){
    const verts=Array.from({length:p.count},(_,i)=>[p.getX(i),p.getY(i),p.getZ(i)]),ix=o.geometry.index.array,f=Array.from({length:ix.length/3},(_,i)=>[ix[i*3],ix[i*3+1],ix[i*3+2]]);
    const solid=closeSurfaceVolume(verts,f,{depth:.045});const chk=topologyReport({...solid,labels:solid.vertices.map((_,i)=>String(i))});
    if(chk.boundaryLoops.length||chk.nonManifold||chk.misoriented||chk.components!==1)throw Error('Eye solid topology invalid');
    const v=new T.BufferGeometry();v.setAttribute('position',new T.Float32BufferAttribute(solid.vertices.flat(),3));const ti=[];for(const f of solid.faces)for(let j=1;j<f.length-1;j++)ti.push(f[0],f[j],f[j+1]);v.setIndex(ti);v.computeVertexNormals();v.computeBoundingSphere();o.geometry.dispose();o.geometry=v;o.userData.solidVolume={vertices:chk.vertices,faces:chk.faces,depth:.045,boundaryLoops:chk.boundaryLoops.length};
   }
 }
 if(eyeInkStudy)refineEyeInk(root,skin,eyeInkStudy);
 if(eyeOpen!==1){
  root.updateMatrixWorld(true);const v=new T.Vector3(),posedSkin=projectedSampler(g);
  for(const o of root.children)if(/^(left|right) (upper eyeliner|fine lower lash|tapered outer wing|shorter lash spike|lower lash|lid crease)$/.test(o.name)){
   const m=o.matrixWorld.clone(),inv=m.clone().invert(),p=o.geometry.attributes.position;
   for(let i=0;i<p.count;i++){
    v.fromBufferAttribute(p,i).applyMatrix4(m);const x=Math.abs(v.x),u=sat((x-eyeShape.inner)/(eyeShape.outer-eyeShape.inner)),base=mix(eyeShape.innerY,eyeShape.outerY,u),newY=base+(v.y-base)*eyeOpen,before=skin(v.x,v.y),after=skin(v.x,newY);
    if(before!==null&&after!==null)v.z+=after-before;v.y=newY;const hit=posedSkin(v.x,v.y);if(hit!==null&&after!==null&&hit>after-.025)v.z=Math.max(v.z,hit+.0025);v.applyMatrix4(inv);p.setXYZ(i,v.x,v.y,v.z)
   }
   p.needsUpdate=true;o.geometry.computeVertexNormals();o.geometry.computeBoundingSphere()
  }
 }
 if(withMouth){
  const lip=root.children.find(x=>x.name==='upper lip ink');if(lip)root.remove(lip);
  // Recessed oral cavity cap behind the genuine open lip boundary. The
  // skin does not cover the narrow opening and no ink stroke fakes a gap.
  const U=data.high.labels.map((v,i)=>v.includes('mouth/ring3')?i:-1).filter(i=>i>=0);
  const ids=data.report.boundaryLoops.find(l=>l.labels.some(x=>x.includes('mouth'))).labels;
  const map=new Map(data.high.labels.map((s,i)=>[s,i])),V=ids.map(s=>data.high.vertices[map.get(s)]);
  const q=V.reduce((a,p)=>a.map((x,i)=>x+p[i]/V.length),[0,0,0]);
  const a=new T.SphereGeometry(1,32,20),oral=new T.Mesh(a,new T.MeshBasicMaterial({color:0x4b2934,side:T.DoubleSide}));
  oral.scale.set(.041,.018,.020);oral.position.set(q[0],q[1],q[2]-.011);oral.name='recessed oral cavity';oral.userData.region='face-anchor';root.add(oral);
  const upper=data.high.labels.map((l,i)=>l.startsWith('v/mouth/ring2/')?data.high.vertices[i]:null).filter(p=>p&&p[1]>=.128).sort((a,b)=>a[0]-b[0]);
  if(upper.length>2){const c=new T.CatmullRomCurve3(upper.map(p=>new T.Vector3(p[0],p[1],p[2]+.0014)),false,'centripetal');const ink=new T.Mesh(new T.TubeGeometry(c,24,.00085,5,false),new T.MeshBasicMaterial({color:0x704b50,side:T.DoubleSide}));ink.name='physical upper lip crease';ink.userData.region='face-anchor';root.add(ink)}


 }
 if(withEars){
  for(const o of [...root.children])if(/^(sloped ear pinna|partial ear rim|inner helix|pinna warm folded ridge) /.test(o.name))root.remove(o);
  // Ink is obtained from the real physical ear rings; no independent
  // painted pinna replaces the connected skin. Thin stylized ridges are
  // fixed anatomical 3D paths on the existing helix and antihelix.
  for(const side of [-1,1]){
   if(earInkStudy){addConformalEarInk(root,data,g,side,earOffset,earInkStudy);continue}
   for(const spec of [{ring:1,a0:55,a1:304,r:.0024,c:0x68414b},{ring:2,a0:75,a1:242,r:.0016,c:0x95636a},{ring:3,a0:105,a1:220,r:.0012,c:0x9e686e}]){
    const prefix='v/ear'+side+'/ring'+spec.ring+'/',pts=[];
    for(const [i,label] of data.high.labels.entries())if(label.startsWith(prefix)){
     const p=data.high.vertices[i],a=(Math.atan2((p[1]-.311-earOffset[1])/.114,(p[2]+.050-earOffset[0])/.076)*180/Math.PI+360)%360;
     if(a>=spec.a0&&a<=spec.a1)pts.push({a,p:[p[0]+side*.0017,p[1],p[2]]})
    }
    pts.sort((a,b)=>a.a-b.a);
    if(pts.length>2){
     const curve=new T.CatmullRomCurve3(pts.map(x=>new T.Vector3(...x.p)),false,'centripetal'),mesh=new T.Mesh(new T.TubeGeometry(curve,Math.max(18,pts.length*4),spec.r,5,false),new T.MeshBasicMaterial({color:spec.c,side:T.DoubleSide}));
     mesh.name='physical ear ring line '+side+' '+spec.ring;mesh.userData.region='face-anchor';root.add(mesh)
    }
   }
  }
 }

 if(faceSculpt||eyeSculpt||cheekStudy||jawStudy)data=sculptBust(root,data,{face:faceSculpt,eye:eyeSculpt,cheek:cheekStudy,jaw:jawStudy});
 if(neckToneStudy){
  // Use the very same neutral occluding head and position slots for
  // every ordinary facial expression; vertex color is not a camera- or
  // pose-dependent correction. Cache a clone before any preview pose.
  const cfg={withMouth,withEars,earOffset,earFork,earRetopo,faceSculpt,eyeSculpt,eyeInkStudy,earLobeStudy,earInkStudy,cheekStudy,jawStudy},key=JSON.stringify(cfg);
  let neutral=neutralToneHeads.get(key);
  if(!neutral){
   if(eyeOpen===1&&mouthOpen===1)neutral=g.clone();
   else neutral=makeProceduralOrbitalBust({...cfg,clothes:false}).root.children.find(x=>x.name==='head').geometry.clone();
   neutralToneHeads.set(key,neutral);if(neutralToneHeads.size>4){const k=neutralToneHeads.keys().next().value;neutralToneHeads.get(k).dispose();neutralToneHeads.delete(k)}
  }
  applyNeckTone(root,neckToneStudy,neutral)
 }
 if(jawInkStudy)applyJawInk(root,data);
 return {root,data};

}

export function makeOrbitalBust(opts={}){return isManjuAuthoringProfile(opts)?makeAuthoredHead(opts):makeProceduralOrbitalBust(opts);}
