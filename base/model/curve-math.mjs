/** Small editable geometric formulas, independent of renderer, units, roles and meshing.
 * Points are finite number arrays (2D/3D or homogeneous coordinates as appropriate).
 * Curves use t in [0,1] by default. B-splines use the supplied knot domain.
 */
const finite = a => typeof a === 'number' && Number.isFinite(a);
const fail = s => { throw new RangeError(s); };
function point(p, d) {
  if (!Array.isArray(p) || !p.length || (d !== undefined && p.length !== d) ||
      !Array.from(p).every(finite)) fail('Expected finite point array of matching dimension');
  return p;
}
function points(p, min = 1) {
  if (!Array.isArray(p) || p.length < min) fail('Too few control points');
  const d = point(p[0]).length;
  return Array.from(p, q => point(q, d));
}
function parameter(t, lo = 0, hi = 1) {
  if (!finite(t) || t < lo || t > hi) fail('Parameter outside its domain');
  return t;
}
const add = (a, b) => a.map((v, i) => v + b[i]);
const sub = (a, b) => a.map((v, i) => v - b[i]);
const mul = (a, s) => a.map(v => v * s);
const blend = (a, b, t) => a.map((v, i) => (1 - t) * v + t * b[i]);
const dot = (a, b) => a.reduce((s, v, i) => s + v * b[i], 0);
const cross = (a,b) => [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]];
const unit = a => {
  const l = Math.hypot(...a);
  if (!(l > 0) || !finite(l)) fail('Undefined direction');
  return a.map(v => v/l);
};

/** De Casteljau: recursively linearly interpolate neighbouring controls.
 * The first and last controls are interpolated; internal controls are handles.
 */
export function bezier(control, t) {
  let q = points(control).map(p => p.slice());
  parameter(t);
  while (q.length > 1) q = q.slice(0, -1).map((p, i) => blend(p, q[i+1], t));
  return point(q[0]);
}

/** Derivative with respect to the original parameter, not a unit tangent. */
export function bezierDerivative(control, t) {
  const p = points(control); parameter(t);
  const n = p.length - 1;
  return n ? bezier(p.slice(0,-1).map((a,i) => mul(sub(p[i+1],a),n)),t) : mul(p[0],0);
}

/** Uniform open-clamped knots for n controls, degree p; domain [0,1]. */
export function clampedKnots(n, p = 3) {
  if (!Number.isInteger(n) || !Number.isInteger(p) || p < 0 || n <= p)
    fail('Need n > degree >= 0');
  return [...Array(p+1).fill(0), ...Array.from({length:n-p-1},(_,i)=>(i+1)/(n-p)),
    ...Array(p+1).fill(1)];
}

function knotsFor(n,p,U) {
  if (!Number.isInteger(n) || !Number.isInteger(p) || p < 0 || n <= p)
    fail('Need n > degree >= 0');
  U ??= clampedKnots(n,p);
  if (!Array.isArray(U) || U.length !== n+p+1 || !Array.from(U).every(finite) ||
      U.some((x,i) => i && x < U[i-1]) || !(U[n]>U[p])) fail('Invalid knot vector');
  let repeats=1;
  for (let i=1;i<U.length;i++) {
    repeats=U[i]===U[i-1]?repeats+1:1;
    if(repeats>p+1)fail('Knot multiplicity exceeds degree + 1');
  }
  return U;
}

/** Cox–de Boor basis on the active span; useful directly as a least-squares design row.
 * With repeated knots, exact internal-knot queries take the right limit.
 * The terminal query uses the left limit, including non-clamped knot vectors.
 */
export function splineBasis(n, p, t, knots) {
  const U = knotsFor(n,p,knots); parameter(t,U[p],U[n]);
  let k=p;
  if(t===U[n]) { k=n-1; while(k>p && U[k]===U[k+1]) k--; }
  else while(k<n-1 && U[k+1]<=t) k++;
  const N=[1], left=[0], right=[0];
  for(let j=1;j<=p;j++){
    left[j]=t-U[k+1-j]; right[j]=U[k+j]-t;
    let saved=0;
    for(let r=0;r<j;r++){
      const den=right[r+1]+left[j-r], z=den===0?0:N[r]/den;
      N[r]=saved+right[r+1]*z; saved=left[j-r]*z;
    }
    N[j]=saved;
  }
  const row=Array(n).fill(0);
  for(let j=0;j<=p;j++) row[k-p+j]=N[j];
  return row;
}

/** Polynomial B-spline, or rational B-spline when positive weights are supplied.
 * C(t) = sum_i N_i(t) w_i P_i / sum_i N_i(t) w_i.
 * In contrast to interpolating Catmull–Rom, intermediate controls generally
 * lie off the curve. Repeated knots reduce continuity.
 */
export function bspline(control,t,{degree=3,knots,weights}={}) {
  const P=points(control), n=P.length;
  if(weights!==undefined && (!Array.isArray(weights) || weights.length!==n ||
    !Array.from(weights).every(w=>finite(w)&&w>0)))fail('Need one positive finite weight per control');
  const N=splineBasis(n,degree,t,knots), out=mul(P[0],0);
  // Normalize weights before summation to avoid unnecessary overflow.
  const wmax=weights?Math.max(...weights.filter((w,i)=>N[i]>0)):1;
  let den=0;
  for(let i=0;i<n;i++){
    if(N[i]===0)continue;
    const q=N[i]*(weights?weights[i]/wmax:1); den+=q;
    for(let j=0;j<out.length;j++)out[j]+=q*P[i][j];
  }
  if(!(den>0) || !finite(den))fail('Undefined spline denominator');
  return point(out.map(x=>x/den));
}

/** Analytic 3D circular arc or helix, with optional linear radius taper:
 * origin + axisUnit * rise*t + ((1-t)*r0+t*r1)*(radial*cos(a)+cross(axisUnit,radial)*sin(a)).
 * radial is a perpendicular vector in length units (initial phase at angle=0);
 * angles in radians, rise in length units along axis. scale multipliers are
 * nonnegative. This is not a generalized-helicoid fitted from images.
 */
export function helicalArc(t,{origin=[0,0,0],axis=[0,1,0],radial=[1,0,0],
  angle=[0,2*Math.PI],rise=0,scale=[1,1]}={}) {
  parameter(t); point(origin,3); point(axis,3); point(radial,3);
  point(angle,2);point(scale,2);
  if(!finite(rise) || scale.some(s=>s<0))fail('Invalid rise or taper');
  const A=unit(axis), R=unit(radial);
  if(Math.abs(dot(A,R))>1e-10)fail('Radial vector must be perpendicular to axis');
  const Q=cross(A,radial), a=(1-t)*angle[0]+t*angle[1], r=(1-t)*scale[0]+t*scale[1];
  return point(add(add(origin,mul(A,rise*t)),mul(add(mul(radial,Math.cos(a)),mul(Q,Math.sin(a))),r)),3);
}

/** Approximate equal travel sampling from a dense polyline's cumulative length.
 * Returns original parameter values and positions freshly evaluated at those t.
 * Increase dense to check convergence; neither length nor equal spacing is exact.
 */
export function sampleArcLength(at,count,{dense=Math.max(128,8*(count-1))}={}) {
  if(typeof at!=='function'||!Number.isInteger(count)||count<2||!Number.isInteger(dense)||dense<count-1)
    fail('Need a curve and valid sampling counts');
  const p=Array.from({length:dense+1},(_,i)=>point(at(i/dense)).slice());
  points(p,2);
  const l=[0];
  for(let i=1;i<p.length;i++)l[i]=l[i-1]+Math.hypot(...sub(p[i],p[i-1]));
  const length=l.at(-1);
  if(!(length>0)||!finite(length))fail('Zero or nonfinite curve length');
  let k=0;
  const t=Array.from({length:count},(_,i)=>{
    if(i===0)return 0;if(i===count-1)return 1;
    const want=i/(count-1)*length;
    while(k+1<dense && l[k+1]<=want)k++;
    if(!(l[k+1]>l[k]))fail('Unresolved arclength sample');
    return (k+(want-l[k])/(l[k+1]-l[k]))/dense;
  });
  const sampled=t.map(x=>point(at(x),p[0].length).slice());
  return {t,points:sampled,length};
}

/** Discrete minimal rotation between successive tangents, seeded by a width axis.
 * Basis convention width × depth = tangent; the root width is projected once.
 * This is the simple rotation method, not Wang et al.'s higher-order
 * double-reflection integrator. No closed-loop holonomy correction is implied.
 * Antiparallel neighbours or tangential root hints are ambiguous; split/resample
 * the guide or choose a meaningful side. Roll is an optional *absolute* per-
 * station angle in radians applied after transport, not incrementally summed.
 */
export function transportFrames(tangents,rootWidth,{roll}={}) {
  const T=points(tangents).map(t=>unit(point(t,3)));
  const hint=unit(point(rootWidth,3));
  if(roll!==undefined && (!Array.isArray(roll)||roll.length!==T.length||
    !Array.from(roll).every(finite)))fail('Invalid roll profile');
  let W=sub(hint,mul(T[0],dot(hint,T[0])));
  if(Math.hypot(...W)<1e-10)fail('Root width is tangent-aligned');
  W=unit(W);
  return T.map((t,i)=>{
    if(i){
      const old=T[i-1], c=Math.max(-1,Math.min(1,dot(old,t))), v=cross(old,t);
      if(1+c<1e-10)fail('Ambiguous antiparallel tangent transport');
      // Rodrigues with v = sin(theta)*axis; handles zero turn continuously.
      W=add(add(W,cross(v,W)),mul(cross(v,cross(v,W)),1/(1+c)));
      W=unit(sub(W,mul(t,dot(W,t))));
    }
    const D=unit(cross(t,W)), a=roll?.[i]??0;
    const width=add(mul(W,Math.cos(a)),mul(D,Math.sin(a)));
    return {tangent:t.slice(),width,depth:unit(cross(t,width))};
  });
}
