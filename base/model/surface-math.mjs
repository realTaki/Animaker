/** Composable reference surfaces. These evaluate points, not mesh topology,
 * skin weights, clearance, material seams or guaranteed injective maps.
 * Use the existing role mesh / grid / shell / sweep exporters for those parts.
 */
import {splineBasis} from './curve-math.mjs';
const finite=x=>typeof x==='number'&&Number.isFinite(x);
const fail=s=>{throw new RangeError(s);};
function point(p,d){
  if(!Array.isArray(p)||!p.length||(d!==undefined&&p.length!==d)||!Array.from(p).every(finite))
    fail('Expected finite point array of matching dimension');
  return p;
}
function uv(u,v){if(!finite(u)||!finite(v)||u<0||u>1||v<0||v>1)fail('Surface parameters outside [0,1]');}
const mix=(a,b,t)=>a.map((x,i)=>(1-t)*x+t*b[i]);
const dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0);
const cross=(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];

/** Ruled surface: u is along both curves; v blends between them.
 * Correspondence/orientation along the two rails is the author's decision.
 */
export function ruledPoint(a,b,u,v){
  uv(u,v);const A=point(a(u)),B=point(b(u),A.length);
  return point(mix(A,B,v));
}

/** Coons bilinear blend. Four edges are parametrized in consistent positive
 * directions: bottom(u)=S(u,0), top(u)=S(u,1), left(v)=S(0,v), right(v)=S(1,v).
 * The ruled blends add; subtract bilinear corner overlap.
 * Exact common corners give C0 shared boundaries; they say nothing about
 * matching cross-edge derivatives/G1, injectivity or source interior shape.
 * A nonzero tolerance is an explicit approximate corner contract, not snapping.
 */
export function coonsPatch({bottom,top,left,right,tolerance=0}){
  if(![bottom,top,left,right].every(f=>typeof f==='function')||!finite(tolerance)||tolerance<0)
    fail('Need four curves and a nonnegative corner tolerance');
  const A=point(bottom(0)).slice(),d=A.length,B=point(bottom(1),d).slice(),
    C=point(top(0),d).slice(),D=point(top(1),d).slice();
  for(const [p,q] of [[A,left(0)],[B,right(0)],[C,left(1)],[D,right(1)]]){
    if(Math.hypot(...point(q,d).map((x,i)=>x-p[i]))>tolerance)fail('Coons corners disagree');
  }
  return (u,v)=>{
    uv(u,v);
    const P=mix(point(bottom(u),d),point(top(u),d),v),
      Q=mix(point(left(v),d),point(right(v),d),u),
      R=mix(mix(A,B,u),mix(C,D,u),v);
    return point(P.map((x,i)=>x+Q[i]-R[i]));
  };
}

/** Tensor product spline with control rows in increasing v, columns increasing u.
 * With positive optional weight matrix this is a rational tensor-product patch.
 * u/v use their respective knot domains. Rectangular grid only; use explicit
 * cages/subdivision or multi-patches for branching/topology.
 */
export function tensorSpline(control,u,v,{degreeU=3,degreeV=3,knotsU,knotsV,weights}={}){
  if(!Array.isArray(control)||!control.length||!Array.isArray(control[0])||!control[0].length)
    fail('Need a rectangular control net');
  const nv=control.length,nu=control[0].length,d=point(control[0][0]).length;
  for(const row of control){
    if(!Array.isArray(row)||row.length!==nu)fail('Nonrectangular control net');
    Array.from(row,p=>point(p,d));
  }
  if(weights!==undefined && (!Array.isArray(weights)||weights.length!==nv||
    !Array.from(weights,row=>Array.isArray(row)&&row.length===nu&&Array.from(row).every(w=>finite(w)&&w>0)).every(Boolean)))
    fail('Invalid positive weight net');
  const U=splineBasis(nu,degreeU,u,knotsU),V=splineBasis(nv,degreeV,v,knotsV);
  const out=Array(d).fill(0);
  let wmax=1;
  if(weights){wmax=0;for(let j=0;j<nv;j++)for(let i=0;i<nu;i++)if(U[i]>0&&V[j]>0)wmax=Math.max(wmax,weights[j][i]);}
  let den=0;
  for(let j=0;j<nv;j++)for(let i=0;i<nu;i++){
    if(U[i]===0||V[j]===0)continue;
    const q=U[i]*V[j]*(weights?weights[j][i]/wmax:1);
    den+=q;for(let k=0;k<d;k++)out[k]+=q*control[j][i][k];
  }
  if(!(den>0)||!finite(den))fail('Undefined surface denominator');
  return point(out.map(x=>x/den));
}

/** One point of a swept section. frame uses width × depth = tangent.
 * section coordinates are authored 2D offsets (e.g. cos/sin, diamond, crescent);
 * halfExtents are scale factors in model units if section is dimensionless.
 * Both extents may vary by station; zero endpoint extents can represent an apex
 * but the caller must choose one shared apex vertex, not a collapsed ring.
 */
export function sweepPoint(center,frame,section,halfExtents=[1,1]){
  point(center,3);point(section,2);point(halfExtents,2);
  if(halfExtents.some(x=>x<0))fail('Negative section extent');
  const W=point(frame?.width,3),D=point(frame?.depth,3),T=point(frame?.tangent,3);
  if([W,D,T].some(x=>Math.abs(dot(x,x)-1)>1e-8)||
    Math.max(Math.abs(dot(W,D)),Math.abs(dot(W,T)),Math.abs(dot(D,T)))>1e-8||
    dot(cross(W,D),T)<1-1e-8)fail('Frame must be right-handed orthonormal');
  return point(center.map((x,i)=>x+section[0]*halfExtents[0]*W[i]+section[1]*halfExtents[1]*D[i]),3);
}
