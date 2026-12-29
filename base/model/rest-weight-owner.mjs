/** Exact native weight owner lookup and paired-boundary assignment.
 * Rest-space only. Use a common verified skin/joint ordering, inverse bind
 * and coordinate frame, certified semantic owner group and row identities.
 * Does not fit a skin field, select bones, normalize/truncate weights, weld
 * geometry, join rings, infer semantic correspondence or transfer material.
 * For authored continuous spatial weights reuse weights.ts::Hang/attach.
 */
const finite=x=>typeof x==='number'&&Number.isFinite(x);
const validId=x=>(typeof x==='string'&&x.length>0)||Number.isSafeInteger(x);
const validName=x=>typeof x==='string'&&x.length>0;
const fail=s=>{throw new RangeError(s)};
const arr=(x,n,ok)=>x!=null&&(Array.isArray(x)||ArrayBuffer.isView(x))&&x.length===n&&Array.from(x).every(ok);
const point=p=>arr(p,3,finite);
const jrow=j=>arr(j,4,x=>Number.isSafeInteger(x)&&x>=0);
const wrow=(w,tol)=>arr(w,4,x=>finite(x)&&x>=0&&x<=1)&&Math.abs(Array.from(w).reduce((a,b)=>a+b,0)-1)<=tol;
const same=(a,b)=>a.length===b.length&&Array.from(a).every((x,i)=>Object.is(x,b[i]));
const coord=p=>Array.from(p,x=>x===0?'0':String(x)).join(',');
const dist=(a,b)=>Math.hypot(...Array.from(a,(x,i)=>x-b[i]));
const label=x=>typeof x+':'+String(x);
function domain(d){if(!validName(d))fail('Explicit verified common skin/rest/bind domain required');return d}
function tolerance(x,name){if(!finite(x)||x<0)fail('Invalid '+name);return x}
function copy(x){return Array.isArray(x)?x.slice():x.slice()}
function effective(r){
  const w=new Map();
  for(let i=0;i<4;i++)if(r.weights[i]>0)w.set(r.joints[i],(w.get(r.joints[i])??0)+r.weights[i]);
  return [...w.entries()].sort((a,b)=>a[0]-b[0]);
}
function effectiveEqual(a,b,tol){
  const A=effective(a),B=effective(b);
  return A.length===B.length&&A.every(([j,w],i)=>j===B[i][0]&&Math.abs(w-B[i][1])<=tol);
}
function rawEqual(a,b){return same(a.joints,b.joints)&&same(a.weights,b.weights)}

/** Build a small authoritative native row table, scoped by explicit semantic
 * group and a common caller-verified domain. Each row:
 * {group, id, point:[x,y,z], joints:[4 native IDs], weights:[4 native values]}.
 * The domain identifies actual compatible skin joint ordering/rest coordinate
 * and bind convention. Caller certifies it from native mesh; this string does
 * not itself verify a skeleton. Distinct intentionally moving pieces belong
 * to distinct groups even if positions coincide. Input rows retained as
 * independent clones; no native weights altered. Exact coordinate buckets
 * are indexed; optional proximity is a bounded scan of one owner group.
 */
export function makeRestWeightOwner({domain:domainId,rows,weightSumTolerance=1e-6}={}){
  const d=domain(domainId),wt=tolerance(weightSumTolerance,'weight sum tolerance');
  if(!Array.isArray(rows)||!rows.length)fail('Nonempty explicit owner row table required');
  const groups=new Map();
  for(const r of rows){
    if(!r||!validName(r.group)||!validId(r.id)||!point(r.point)||!jrow(r.joints)||!wrow(r.weights,wt))fail('Invalid authoritative native row');
    let g=groups.get(r.group);
    if(!g){g={byId:new Map(),sites:new Map()};groups.set(r.group,g)}
    if(g.byId.has(r.id))fail('Duplicate owner identity within semantic group');
    const x={group:r.group,id:r.id,point:Array.from(r.point),joints:Array.from(r.joints),weights:Array.from(r.weights)};
    g.byId.set(x.id,x);const k=coord(x.point),site=g.sites.get(k)??[];site.push(x);g.sites.set(k,site);
  }
  for(const g of groups.values())for(const q of g.sites.values())q.sort((a,b)=>label(a.id)<label(b.id)?-1:label(a.id)>label(b.id)?1:0);
  const unresolved=(reason,detail={})=>({status:'unqualified',reason,...detail});
  function result(r,distance,method,bucket){
    return {status:'qualified',group:r.group,ownerId:r.id,distance,method,
      coincidentOwnerIds:bucket.map(x=>x.id),point:r.point.slice(),
      joints:r.joints.slice(),weights:r.weights.slice()};
  }
  function choose(site,distance,method){
    // Equality of effective influences is not sufficient for exact native
    // row assignment if slot order/normalization differs. Require a named
    // authoritative row rather than silently repacking/averaging a conflict.
    if(!site.every(x=>rawEqual(x,site[0])))return unresolved('conflicting_coincident_owner_rows',{
       candidateIds:site.map(x=>x.id),distance,effectiveWeightsAgree:site.every(x=>effectiveEqual(x,site[0],wt))});
    return result(site[0],distance,method,site);
  }
  /** Exact point lookup within specified owner group by default. Explicit id
   * asserts known material row and verifies actual rest-space distance. If id
   * omitted, exact coincident raw weights must agree; no implicit tie rule for
   * unequal slots. Optional maxDistance >0 must be explicitly justified by
   * caller-certified group; only one distinct rest site inside radius accepted,
   * *not* nearest-of-many. Missing/conflicting sites return unknown status.
   */
  function query({domain:from,group,point:p,id,maxDistance=0}={}){
    const md=tolerance(maxDistance,'rest position tolerance');
    if(from!==d)return unresolved('incompatible_skin_bind_rest_domain');
    if(!validName(group)||!point(p)||(id!==undefined&&!validId(id)))fail('Explicit semantic owner group and finite rest point required');
    const g=groups.get(group);if(!g)return unresolved('unknown_owner_group');
    if(id!==undefined){
      const r=g.byId.get(id);if(!r)return unresolved('unknown_explicit_owner_row');
      const distance=dist(r.point,p);
      if(distance>md)return unresolved('explicit_owner_position_mismatch',{candidateIds:[r.id],distance,limit:md});
      return result(r,distance,distance===0?'explicit_exact_row':'explicit_tolerated_row',[r]);
    }
    const direct=g.sites.get(coord(p));
    if(direct)return choose(direct,0,'exact_rest_site');
    if(md===0)return unresolved('no_exact_owner_site');
    const near=[];
    for(const q of g.sites.values()){
      const m=dist(q[0].point,p);if(m<=md){near.push({q,m});if(near.length>1)return unresolved('ambiguous_proximity',{candidateIds:near.flatMap(x=>x.q.map(r=>r.id)),limit:md})}
    }
    if(!near.length)return unresolved('no_owner_site_in_radius',{limit:md});
    return choose(near[0].q,near[0].m,'unique_owner_site_within_explicit_radius');
  }
  return Object.freeze({domain:d,weightSumTolerance:wt,ownerRows:rows.length,groups:groups.size,query});
}

/** Copy only native joint/weight slots from explicitly qualified owner rows.
 * target flat arrays: {domain,positions:3N,joints:4N,weights:4N}; Array or
 * typed arrays. pairs: [{targetRow,group,ownerId?}]. maxDistance default 0.
 * Every requested row is verified first. Unknown/mismatch/duplicate target,
 * invalid native data or precision loss fails closed (no returned edit).
 * On success return new joints and weights arrays of original constructors.
 * Positions, UV, normals, indices, material, transforms and rig stay outside.
 * Callers explicitly apply result to native mesh and check posed continuity.
 */
export function assignPairedBoundaryWeights(target,owner,pairs,{maxDistance=0}={}){
  if(!owner||typeof owner.query!=='function'||!validName(owner.domain)||!finite(owner.weightSumTolerance))fail('Explicit weight owner table required');
  const d=tolerance(maxDistance,'rest position tolerance');
  if(!target||!validName(target.domain)||!Array.isArray(pairs)||!pairs.length)fail('Explicit target and paired row roster required');
  if(target.domain!==owner.domain)return {status:'unqualified',reason:'incompatible_skin_bind_rest_domain',joints:null,weights:null,rows:[]};
  const P=target.positions,J=target.joints,W=target.weights;
  if(!P||P.length%3||!P.length||!arr(P,P.length,finite))fail('Finite flat target positions required');
  const n=P.length/3;
  if(!arr(J,n*4,x=>Number.isSafeInteger(x)&&x>=0)||!arr(W,n*4,x=>finite(x)&&x>=0&&x<=1))fail('Flat native joint/weight slots required');
  for(let i=0;i<n;i++)if(!wrow(W.slice(4*i,4*i+4),owner.weightSumTolerance))fail('Invalid native target weight sum');
  const seen=new Set();
  const rows=pairs.map(x=>{
    if(!x||!Number.isInteger(x.targetRow)||x.targetRow<0||x.targetRow>=n||seen.has(x.targetRow))fail('Invalid or duplicate target row');
    seen.add(x.targetRow);const p=Array.from(P.slice(3*x.targetRow,3*x.targetRow+3));
    return {targetRow:x.targetRow,...owner.query({domain:target.domain,group:x.group,point:p,id:x.ownerId,maxDistance:d})};
  });
  if(rows.some(r=>r.status!=='qualified'))return {status:'unqualified',reason:'one_or_more_owner_rows_unqualified',joints:null,weights:null,rows};
  const joints=copy(J),weights=copy(W);let changedRows=0;
  for(const r of rows){
    const i=r.targetRow,k=4*i;
    if(!same(J.slice(k,k+4),r.joints)||!same(W.slice(k,k+4),r.weights))changedRows++;
    for(let j=0;j<4;j++){joints[k+j]=r.joints[j];weights[k+j]=r.weights[j]}
    if(!same(joints.slice(k,k+4),r.joints)||!same(weights.slice(k,k+4),r.weights))
      return {status:'unqualified',reason:'destination_native_precision_or_joint_capacity',joints:null,weights:null,rows};
  }
  return {status:'qualified',joints,weights,rows,assignedRows:rows.length,changedRows,scope:'native slot copy only, caller verifies common bind and actual poses'};
}
