import * as T from 'three';
import {projectedSampler} from '../../base/neutral-study/projected-anchor.mjs';
const sat=x=>Math.max(0,Math.min(1,x)),smooth=x=>{x=sat(x);return x*x*(3-2*x)};
const radial=[0,.32,1,.65,.25];
// Local connected ear-lobe edit. The semantic patch rim, its neighboring
// head cage, and the rest of the character are untouched. Edge and face
// labels inherit a mean of their actual original source ring weights.
export function earLobePoint(p,label,mode=true){
 const tokens=label.replace(/^[vef]\//,'').split('|');
 const weights=mode==='rim'?[0,.65,1,.55,.20]:radial;
 let w=0;for(const t of tokens){const m=/ear-?1\/ring([0-4])\//.exec(t);w+=(m?weights[+m[1]]:/ear-?1\/cap/.test(t) ? .12 : 0)/tokens.length}
 if(!w)return p.slice();
 const [x,y,z]=p,a=w*smooth((.30-y)/.08)*Math.exp(-(((z-.020)/.085)**2));
 if(mode==='rim')return [x-Math.sign(x)*.010*a,y-.024*a,z+.004*a];
 return [x+Math.sign(x)*(mode==='balanced'?-.006:.016)*a,y-(mode==='balanced'?.028:.032)*a,z+.008*a];
}
function collect(data,side,r,earOffset){
 const out=[],prefix='v/ear'+side+'/ring'+r+'/';
 for(const [i,k] of data.high.labels.entries())if(k.startsWith(prefix)){
  const p=data.high.vertices[i],a=(Math.atan2((p[1]-.311-earOffset[1])/.114,(p[2]+.050-earOffset[0])/.076)*180/Math.PI+360)%360;
  out.push({a,p})
 }
 return out.sort((a,b)=>a.a-b.a)
}
function drawSurfaceArc(points,g,side,radius,color,name){
 if(points.length<3)throw Error('Ear arc needs three actual semantic points');
 const sampler=projectedSampler(g,[2,1,0],side),path=new T.CatmullRomCurve3(points.map(p=>new T.Vector3(0,p[1],p[2])),false,'centripetal'),P=[];
 for(let i=0;i<=80;i++){
  const p=path.getPoint(i/80),x=sampler(p.z,p.y);
  if(x===null)throw Error('Ear path leaves actual skin');
  P.push(new T.Vector3(x+side*.0025,p.y,p.z))
 }
 const curve=new T.CatmullRomCurve3(P,false,'centripetal'),mesh=new T.Mesh(new T.TubeGeometry(curve,80,radius,6,false),new T.MeshBasicMaterial({color,side:T.DoubleSide}));
 mesh.name=name;mesh.userData.region='face-anchor';return mesh;
}

// Outer folded lobe can be locally overhung. Sorting polar landmarks
// and fitting an arc-length cubic can jump across the visible side
// projection's depth discontinuity. Instead follow the actual
// connected ring's high-resolution edges and their own vertex normals.
// Every path segment remains on a real mesh edge plus a tiny offset.
function drawTopologyOuterArc(data,g,side,earOffset,name){
 const labels=data.high.labels,map=new Map(labels.map((s,i)=>[s,i])),prefix='ear'+side+'/ring1/',N=30;
 const nodes=Array.from({length:N},(_,k)=>map.get('v/'+prefix+k));
 if(nodes.some(i=>i===undefined))throw Error('Missing actual ear rim ring');
 const selected=nodes.map(i=>{const p=data.high.vertices[i],a=(Math.atan2((p[1]-.311-earOffset[1])/.114,(p[2]+.050-earOffset[0])/.076)*180/Math.PI+360)%360;return a>=55&&a<=310});
 // Find the longest contiguous true ring arc, not an assumed polar
 // ordering of points. Ring 1 is nonuniform and may double back at
 // the lobe; label order preserves the actual edge connectivity.
 let best=[];
 for(let k=0;k<N;k++){
  if(!selected[k])continue;let q=[];
  for(let j=0;j<N&&selected[(k+j)%N];j++)q.push((k+j)%N);
  if(q.length>best.length)best=q
 }
 if(best.length<6)throw Error('Ear rim arc not connected');
 const P=[],pos=g.attributes.position,nor=g.attributes.normal;
 const point=i=>new T.Vector3().fromBufferAttribute(pos,i).addScaledVector(new T.Vector3().fromBufferAttribute(nor,i).normalize(),.0020);
 for(let j=0;j<best.length;j++){
  const k=best[j];P.push(point(nodes[k]));
  if(j+1<best.length){
   const a=prefix+k,b=prefix+best[j+1],e=map.get('e/'+[a,b].sort().join('|'));
   if(e===undefined)throw Error('Missing subdivided rim edge coordinate');
   P.push(point(e))
  }
 }
 const curve=new T.CurvePath();for(let j=1;j<P.length;j++)curve.add(new T.LineCurve3(P[j-1],P[j]));
 const mesh=new T.Mesh(new T.TubeGeometry(curve,80,.00265,6,false),new T.MeshBasicMaterial({color:0x5e3d43,side:T.DoubleSide}));
 mesh.name=name;mesh.userData.region='face-anchor';return mesh
}

// Actual ink accent lies on the reconstructed pinna's outer side intersection;
// it does not draw a separate ear image or replace the existing fold topology.
// Use no camera, backface trick, or angle state.
export function addConformalEarInk(root,data,g,side,earOffset,mode=true){
 const ring=n=>collect(data,side,n,earOffset),loops=[ring(1),ring(2),ring(3),ring(4)];
 if(mode==='topology')root.add(drawTopologyOuterArc(data,g,side,earOffset,'physical ear ring line '+side+' 1'));
 for(const [n,lo,hi,r,c] of [...(mode==='topology'?[]:[[1,55,310,.00265,0x5e3d43]]),[2,75,250,.0020,0x825157]]){
  const pts=loops[n-1].filter(q=>q.a>=lo&&q.a<=hi).map(q=>q.p);
  root.add(drawSurfaceArc(pts,g,side,r,c,'physical ear ring line '+side+' '+n))
 }
 const near=(r,a)=>loops[r-1].reduce((best,q)=>Math.abs(q.a-a)<Math.abs(best.a-a)?q:best).p;
 const branch=[near(2,75),near(3,92),near(4,155),near(3,230)];
 root.add(drawSurfaceArc(branch,g,side,.00185,0x8b5659,'physical ear ring line '+side+' 3'));
 const fork=[near(3,45),near(3,100),near(4,155)];
 root.add(drawSurfaceArc(fork,g,side,.0015,0x956269,'physical ear fork line '+side));
}
