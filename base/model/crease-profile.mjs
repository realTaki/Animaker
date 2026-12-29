/** Optional transparent continuous truncated-power profiles.
 * Coefficients are signed polynomial/hinge weights, not interpolation handles.
 * The math is independent of mesh topology and units; it does not guarantee
 * injectivity, fold direction, seam compatibility or collision clearance.
 */
import {bezier} from './curve-math.mjs';
const finite=x=>typeof x==='number'&&Number.isFinite(x);
function fail(message){throw new RangeError(message);}
function unit(t){if(!finite(t)||t<0||t>1)fail('Profile parameter outside [0,1]');return t;}

/** Continuous profile basis: [1,t,...,t^degree, (t−k1)_+^p1,...].
 * A power-one hinge changes slope at its knot (C0); higher powers respectively
 * retain more derivatives. Knots are strict interior, ascending and unique.
 */
export function truncatedPowerBasis(t,{degree=2,hinges=[]}={}){
  unit(t);
  if(!Number.isInteger(degree)||degree<0||degree>12||!Array.isArray(hinges))fail('Invalid polynomial degree or hinges');
  const values=Array.from({length:degree+1},(_,i)=>t**i);
  let last=0;
  for(const h of hinges){
    if(!h||!finite(h.knot)||h.knot<=last||h.knot>=1||!Number.isInteger(h.power)||h.power<1||h.power>12)
      fail('Need ascending interior knots and finite positive integer hinge powers');
    values.push(Math.max(0,t-h.knot)**h.power);
    last=h.knot;
  }
  return values;
}

/** Evaluate S(u,v)=sum_j H_j(v) * Bezier(control[j],u).
 * Control rows correspond to v-basis coefficients, with u-Bezier handles
 * in each row (same row/column convention as tensorSpline).
 * The optional profile specification is shared with truncatedPowerBasis.
 */
export function tensorHingePoint(control,u,v,spec={}){
  unit(u);const B=truncatedPowerBasis(v,spec);
  if(!Array.isArray(control)||control.length!==B.length||!Array.isArray(control[0])||!control[0].length)
    fail('Need one nonempty control row per profile coefficient');
  const nu=control[0].length;
  let out=null;
  for(let j=0;j<B.length;j++){
    const row=control[j];
    if(!Array.isArray(row)||row.length!==nu)fail('Nonrectangular coefficient net');
    const q=bezier(row,u);
    if(out===null)out=Array(q.length).fill(0);
    if(q.length!==out.length)fail('Inconsistent point dimensions');
    for(let i=0;i<out.length;i++)out[i]+=B[j]*q[i];
  }
  if(!out||!out.every(finite))fail('Nonfinite profile output');
  return out;
}
