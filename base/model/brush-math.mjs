/** Editable brush envelopes, cross sections and station rings.
 * No source model, renderer, mesh connectivity, UV, caps, or fit. Lengths
 * are in the caller's units; normalized section coordinates use x and z.
 * Change the explicit controls/formulas for each artwork.
 */
import {transportFrames} from './curve-math.mjs';
import {sweepPoint} from './surface-math.mjs';
const ok=x=>typeof x==='number'&&Number.isFinite(x);
const fail=s=>{throw new RangeError(s);};
const range=(x,a,b)=>ok(x)&&x>=a&&x<=b;
const lerp=(a,b,t)=>(1-t)*a+t*b;
const cross=(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];
const vector=(x,n)=>Array.isArray(x)&&x.length===n&&Array.from(x).every(ok);

/** Piecewise half-sine envelope: physical root, peak, tip and peak location.
 * With root=tip=0 this is pointed at both ends; root=peak, peakAt=0,
 * tip=0 is a broad-root tapered tip. Independent exponents let the two
 * slopes change (the default 1 is the historical simple half-sine).
 * No implicit minimum radius: an actual zero is preserved.
 */
export function sineTaper(t,{root=0,peak=1,peakAt=.5,tip=0,risePower=1,fallPower=1}={}){
  if(!range(t,0,1)||!range(peakAt,0,1)||![root,peak,tip].every(x=>ok(x)&&x>=0)||
     peak<Math.max(root,tip)||!ok(risePower)||!ok(fallPower)||risePower<=0||fallPower<=0||
     peakAt===0&&root!==peak||peakAt===1&&tip!==peak)fail('Invalid taper controls');
  if(t===0)return root;if(t===1)return tip;if(t===peakAt)return peak;
  if(t<peakAt)return root+(peak-root)*Math.sin(Math.PI*t/(2*peakAt))**risePower;
  return tip+(peak-tip)*Math.sin(Math.PI*(1-t)/(2*(1-peakAt)))**fallPower;
}

/** Independent physical half-width, half-depth, roll in radians by station.
 * Rows [t,halfWidth,halfDepth,roll] with strict increasing t in [0,1].
 * Angles are intentionally unwrapped (e.g. 170°→190°, not 170°→−170°).
 * Width and depth are not coupled or clamped. Use physical measured units.
 */
export function brushProfileAt(rows,t){
  if(!range(t,0,1)||!Array.isArray(rows)||rows.length<2||!Array.from(rows).every(r=>vector(r,4))||
     rows[0][0]!==0||rows.at(-1)[0]!==1||
     rows.some((r,i)=>r[1]<0||r[2]<0||i>0&&r[0]<=rows[i-1][0]))fail('Invalid profile rows');
  if(t===1)return {halfWidth:rows.at(-1)[1],halfDepth:rows.at(-1)[2],roll:rows.at(-1)[3]};
  let i=0;while(i<rows.length-2&&rows[i+1][0]<t)i++;
  const a=rows[i],b=rows[i+1],f=(t-a[0])/(b[0]-a[0]);
  return {halfWidth:lerp(a[1],b[1],f),halfDepth:lerp(a[2],b[2],f),roll:lerp(a[3],b[3],f)};
}

/** Smooth ridge shape over normalized x∈[-1,1]:
 * d is distance from the authored ridge relative to its own side length.
 * (1-d²)^power gives half ellipse at .5, parabola at 1, narrower at >1.
 * Both edges are 0, ridge is 1, with independent left/right widths.
 */
export function ridgeEnvelope(x,ridgeX=0,power=.5){
  if(!range(x,-1,1)||!ok(ridgeX)||Math.abs(ridgeX)>=1||!ok(power)||power<=0)
    fail('Invalid ridge coordinates or power');
  const d=x<ridgeX?(ridgeX-x)/(ridgeX+1):(x-ridgeX)/(1-ridgeX);
  return Math.max(0,1-d*d)**power;
}
function shapeControls({edge=0,crest=1,back=-1,ridgeX=0,backRidgeX=0,frontPower=.5,backPower=.5}={}){
  if(![edge,crest,back,ridgeX,backRidgeX,frontPower,backPower].every(ok)||
     crest<edge||back>edge||crest===back||Math.abs(ridgeX)>=1||Math.abs(backRidgeX)>=1||
     frontPower<=0||backPower<=0)fail('Invalid section depths or ridge');
  return {edge,crest,back,ridgeX,backRidgeX,frontPower,backPower};
}

/** At normalized x, separate front/back depths with shared edge depth.
 * Symmetric default lens spans z=-1..1. edge=back=-1 yields flat back;
 * bias either ridge independently. These are section coordinates, so
 * actual total thickness is (crest-back)*halfDepth, not necessarily 2*scale.
 */
export function brushDepths(x,opts={}){
  const s=shapeControls(opts);
  return {
    front:s.edge+(s.crest-s.edge)*ridgeEnvelope(x,s.ridgeX,s.frontPower),
    back:s.edge+(s.back-s.edge)*ridgeEnvelope(x,s.backRidgeX,s.backPower)
  };
}

/** Ordered CCW outline of a sampled smooth lens (from positive edge, front
 * to negative edge, back to positive edge). True edge and ridge samples
 * included; shared edges appear once. Even step counts split at each ridge,
 * allowing asymmetric x spacing without changing topology.
 */
export function smoothBrushSection({frontSteps=8,backSteps=4,...opts}={}){
  if(!Number.isInteger(frontSteps)||frontSteps<2||frontSteps%2||
     !Number.isInteger(backSteps)||backSteps<2||backSteps%2)fail('Even positive section segment counts required');
  const s=shapeControls(opts);
  const split=(a,m,b,n)=>Array.from({length:n+1},(_,i)=>i<=n/2?lerp(a,m,i/(n/2)):lerp(m,b,(i-n/2)/(n/2)));
  const front=split(1,s.ridgeX,-1,frontSteps).map(x=>[x,brushDepths(x,s).front]);
  const back=split(-1,s.backRidgeX,1,backSteps).slice(1,-1).map(x=>[x,brushDepths(x,s).back]);
  return [...front,...back];
}

/** 8-point faceted brush with independent explicit ridge/shoulder and back.
 * Default reproduces historical Q3/e21 B's signed flat-back profile:
 * [1,-1],[.6,.5],[0,1],[-.6,.5],[-1,-1],[-.6,-1],[0,-1],[.6,-1].
 * Shift ridgeX to move only three front points; back control is independent.
 * shoulderFraction is the fraction from ridge toward its own edge.
 */
export function facetedBrushSection({
  edge=-1,crest=1,back=-1,ridgeX=0,backRidgeX=0,shoulderFraction=.6,shoulderDepth=.5,
  backShoulderDepth=back
}={}){
  shapeControls({edge,crest,back,ridgeX,backRidgeX});
  if(!ok(shoulderFraction)||shoulderFraction<=0||shoulderFraction>=1||
     !range(shoulderDepth,edge,crest)||!range(backShoulderDepth,back,edge))
    fail('Invalid faceted shoulder');
  const left=x=>lerp(x,-1,shoulderFraction),right=x=>lerp(x,1,shoulderFraction);
  return [[1,edge],[right(ridgeX),shoulderDepth],[ridgeX,crest],[left(ridgeX),shoulderDepth],
    [-1,edge],[left(backRidgeX),backShoulderDepth],[backRidgeX,back],[right(backRidgeX),backShoulderDepth]];
}

/** Author an explicit section-normal direction, projected by the underlying
 * frame construction. The normal defines positive depth, tangent follows
 * the guide. Roll is an additional absolute twist. If normal is parallel to
 * tangent, choose a valid root normal/side or transport from nearby station.
 */
export function frameFromSectionNormal(tangent,normal,roll=0){
  if(!vector(tangent,3)||!vector(normal,3)||!ok(roll))fail('Invalid section frame vectors');
  const nt=Math.hypot(...tangent),nn=Math.hypot(...normal);
  if(!(nt>0)||!(nn>0)||!ok(nt)||!ok(nn))fail('Undefined normal or tangent');
  const T=tangent.map(x=>x/nt),N=normal.map(x=>x/nn),W=cross(N,T);
  if(Math.hypot(...W)<1e-10)fail('Section normal is tangent-aligned');
  // depth × tangent = width; transportFrames handles the absolute roll.
  return transportFrames([T],W,{roll:[roll]})[0];
}

/** Apply any authored polygon to one station. Choose a proper endpoint apex
 * when both extents are zero (one point, never eight coincident rows).
 * A one-dimensional collapsed section isn't a closed 3D ring; explicitly
 * choose a sheet/rail representation or positive physical extents.
 */
export function brushRing(center,frame,section,halfWidth,halfDepth){
  if(![halfWidth,halfDepth].every(x=>ok(x)&&x>=0))fail('Invalid section scales');
  if(halfWidth===0&&halfDepth===0)return [sweepPoint(center,frame,[0,0],[0,0])];
  if(halfWidth===0||halfDepth===0)fail('Partly collapsed solid section');
  if(!Array.isArray(section)||section.length<3||!Array.from(section).every(p=>vector(p,2))||
    new Set(section.map(p=>p.join(','))).size!==section.length)fail('Need an ordered nonduplicated section polygon');
  const area=section.reduce((s,p,i)=>{const q=section[(i+1)%section.length];return s+p[0]*q[1]-q[0]*p[1]},0);
  if(!ok(area)||area===0)fail('Zero section polygon area');
  return section.map(p=>sweepPoint(center,frame,p,[halfWidth,halfDepth]));
}
