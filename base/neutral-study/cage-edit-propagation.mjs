/** Geometry-only small-edit propagation on one stable indexed authoring cage.
 * Uses the same reusable Catmull–Clark implementation as the actual role.
 * No cameras, pose solving, materials, attached part edits, or scene state.
 * A successful result is a candidate, still requiring real intersection,
 * attachment, expression, and visual verification before role promotion. */
import {subdivideMesh} from './subdivide-quad.mjs';
import {validateAssetTopology} from './editable-asset.mjs';

const finite3=p=>Array.isArray(p)&&p.length===3&&p.every(Number.isFinite);
const sub=(a,b)=>a.map((x,i)=>x-b[i]);
const cross=(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];
const dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0);
const length=p=>Math.hypot(...p);
const labelsOkay=(L,n)=>Array.isArray(L)&&L.length===n&&L.every(x=>typeof x==='string'&&x.length>0)&&new Set(L).size===n;
const indexed=i=>i instanceof Uint8Array||i instanceof Uint16Array||i instanceof Uint32Array;
const sameFaces=(a,b)=>Array.isArray(a)&&Array.isArray(b)&&a.length===b.length&&a.every((f,j)=>Array.isArray(f)&&Array.isArray(b[j])&&f.length===b[j].length&&f.every((x,k)=>x===b[j][k]));
const sameLabels=(a,b)=>Array.isArray(a)&&Array.isArray(b)&&a.length===b.length&&a.every((x,i)=>x===b[i]);
const frozenFaces=F=>Object.freeze(F.map(f=>Object.freeze(f.slice())));
const boundIdentities=new WeakSet();

function inspectSurface(faces,count){
  if(count<3||!faces.length)throw Error('Editable cage must have actual used geometry');
  const edges=new Map(),neighbors=Array.from({length:count},()=>new Set()),links=Array.from({length:count},()=>new Map());
  for(const f of faces)for(let j=0;j<f.length;j++){
    const a=f[j],b=f[(j+1)%f.length],lo=Math.min(a,b),hi=Math.max(a,b),k=lo+':'+hi;
    neighbors[a].add(b);neighbors[b].add(a);
    // The vertex link consists of its incident face-corner prev/next
    // pairs. Edge incidence alone cannot detect two fans joined at a point.
    const prev=f[(j+f.length-1)%f.length],next=b,link=links[a];
    if(!link.has(prev))link.set(prev,new Set());if(!link.has(next))link.set(next,new Set());
    if(link.get(prev).has(next)||link.get(next).has(prev))throw Error('Repeated edge in editable vertex link');
    link.get(prev).add(next);link.get(next).add(prev);
    const e=edges.get(k)??{lo,hi,count:0,direction:0};e.count++;e.direction+=a===lo?1:-1;edges.set(k,e);
  }
  const boundary=new Set(),degree=new Map();
  for(const e of edges.values()){
    if(e.count>2||(e.count===2&&e.direction!==0))throw Error('Nonmanifold or inconsistently wound editable cage');
    if(e.count===1){boundary.add(e.lo);boundary.add(e.hi);degree.set(e.lo,(degree.get(e.lo)??0)+1);degree.set(e.hi,(degree.get(e.hi)??0)+1);}
  }
  if([...degree.values()].some(n=>n!==2)||neighbors.some(n=>!n.size))throw Error('Irregular boundary or isolated editable vertex');
  for(const [i,L] of links.entries()){
    if(L.size!==neighbors[i].size||!L.size)throw Error('Incomplete editable vertex link');
    const deg=[...L.values()].map(v=>v.size),ones=deg.filter(x=>x===1).length;
    if(deg.some(x=>x<1||x>2)||(boundary.has(i)?ones!==2:ones!==0))throw Error('Editable vertex link must be one boundary path or closed cycle');
    const k=L.keys().next().value,seen=new Set([k]),q=[k];for(let j=0;j<q.length;j++)for(const n of L.get(q[j]))if(!seen.has(n)){seen.add(n);q.push(n)}
    if(seen.size!==L.size)throw Error('Nonmanifold disconnected editable vertex link');
  }
  const visited=new Set([0]),queue=[0];for(let k=0;k<queue.length;k++)for(const v of neighbors[queue[k]])if(!visited.has(v)){visited.add(v);queue.push(v);}
  if(queue.length!==count)throw Error('Editable cage must be one connected surface');
  return boundary;
}
function lineageLabels(mesh){
  // The numeric topology slot ordering is authoritative. These generated
  // IDs are a new-role convenience; already-authored role labels remain
  // unchanged and are explicitly supplied to propagateSmallCageEdit.
  const L=mesh.labels,ids=L.map(s=>JSON.stringify(['v',s])),E=new Set();
  for(const f of mesh.faces)for(let i=0;i<f.length;i++){
    const q=JSON.stringify(['e',...[L[f[i]],L[f[(i+1)%f.length]]].sort()]);if(!E.has(q)){E.add(q);ids.push(q);}
  }
  for(const f of mesh.faces)ids.push(JSON.stringify(['f',...f.map(i=>L[i]).sort()]));
  return ids;
}
export function deterministicCageRefinement(low,levels=1){
  validateAssetTopology(low);if(!Number.isInteger(levels)||levels<1||levels>3)throw Error('Supported fixed subdivision depth: 1 to 3');
  inspectSurface(low.faces,low.vertices.length);
  let r={vertices:low.vertices.map(p=>p.slice()),faces:low.faces.map(f=>f.slice()),labels:low.labels.slice()};
  for(let i=0;i<levels;i++){
    const labels=lineageLabels(r),s=subdivideMesh(r);if(!labelsOkay(labels,s.vertices.length))throw Error('Subdivision identity mismatch');r={...s,labels};
  }
  return r;
}
/** Bind once from the independently accepted immutable role topology,
 * BEFORE creating/editing candidate data. Canonical new roles derive high
 * IDs from the accepted low topology. An existing role may supply its
 * independently recorded trusted ordered high labels (e.g. its accepted
 * authoring asset), never obtain them from a candidate being tested.
 * sourceId records the immutable source revision/receipt; this synchronous
 * utility cannot itself authenticate the external source. Frozen returned
 * arrays and identity branding guard accidental/spoofed candidate reorder;
 * callers remain responsible for choosing the real trusted origin. */
export function bindCageEditIdentity({low,levels=1,sourceId,trustedHighLabels=null}={}){
  if(typeof sourceId!=='string'||!sourceId.trim())throw Error('Trusted prior role/topology source ID required');
  const s=deterministicCageRefinement(low,levels),highLabels=trustedHighLabels??s.labels;
  if(!labelsOkay(highLabels,s.vertices.length))throw Error('Invalid trusted ordered high IDs');
  const identity=Object.freeze({sourceId,levels,labelOrigin:trustedHighLabels===null?'deterministic':'trusted-authored',lowLabels:Object.freeze(low.labels.slice()),lowFaces:frozenFaces(low.faces),highLabels:Object.freeze(highLabels.slice()),highFaces:frozenFaces(s.faces)});
  boundIdentities.add(identity);return identity;
}
function protectedSlots(ids,map,kind){
  if(!Array.isArray(ids)||new Set(ids).size!==ids.length)throw Error('Invalid duplicate or non-array protected '+kind+' IDs');
  return ids.map(id=>{if(typeof id!=='string'||!map.has(id))throw Error('Unknown protected '+kind+' ID '+id);return map.get(id);});
}
function triNormal(P,i,j,k){
  const p=n=>[P[3*n],P[3*n+1],P[3*n+2]],a=p(i);return cross(sub(p(j),a),sub(p(k),a));
}

/**
 * identity = immutable snapshot from bindCageEditIdentity on trusted prior role.
 * low = {vertices:[[x,y,z]],faces:[[v0,v1,..]],labels:[stable low IDs]}.
 * high = {positions:Float32Array (actual refined shape),faces,indices:
 * unsigned typed triangles,labels:[stable actual high IDs in exact order]}.
 * edits are [{id:lowLabel,delta:[x,y,z]}]; maxLowStep/maxHighStep and
 * minimumArea are explicit in caller local units / squared units. The
 * actual high quad connectivity must equal deterministic subdivision
 * exactly. Open boundaries are always protected in this narrow version.
 * Additional protected semantic anchors are explicit IDs, not coordinates.
 */
export function propagateSmallCageEdit({identity,low,high,levels=1,edits,protectedLowIds=[],protectedHighIds=[],units,maxLowStep,maxHighStep,minimumArea,minimumNormalDot=.90,minimumAreaRatio=.5,maximumAreaRatio=2}={}){
  if(typeof units!=='string'||!units.trim()||![maxLowStep,maxHighStep,minimumArea,minimumNormalDot,minimumAreaRatio,maximumAreaRatio].every(Number.isFinite)||!(maxLowStep>0&&maxHighStep>0&&minimumArea>0&&minimumNormalDot>0&&minimumNormalDot<=1&&minimumAreaRatio>0&&minimumAreaRatio<=1&&maximumAreaRatio>=1))throw Error('Explicit local units and valid displacement/area/normal gates required');
  if(!identity||!boundIdentities.has(identity)||identity.levels!==levels||!sameLabels(low?.labels,identity.lowLabels)||!sameFaces(low?.faces,identity.lowFaces))throw Error('Candidate low topology/ordered IDs do not match trusted prior identity');
  if(!sameLabels(high?.labels,identity.highLabels)||!sameFaces(high?.faces,identity.highFaces))throw Error('Candidate high topology/ordered IDs do not match trusted prior identity');
  const base=deterministicCageRefinement(low,levels),P=high?.positions,I=high?.indices,L=high?.labels,F=high?.faces;
  if(!(P instanceof Float32Array)||P.length!==3*base.vertices.length||!P.every(Number.isFinite)||!indexed(I)||!labelsOkay(L,base.vertices.length)||!Array.isArray(F)||!sameFaces(F,base.faces))throw Error('Actual high positions/IDs/topology do not match stable deterministic refinement');
  const tri=F.flatMap(f=>f.slice(1,-1).flatMap((_,i)=>[f[0],f[i+1],f[i+2]]));if(I.length!==tri.length||I.some((v,i)=>v!==tri[i]))throw Error('Actual high triangle indices do not preserve authored polygon order');
  const lowOpen=inspectSurface(low.faces,low.vertices.length),highOpen=inspectSurface(F,P.length/3),lowIds=new Map(low.labels.map((x,i)=>[x,i])),highIds=new Map(L.map((x,i)=>[x,i]));
  const lowProtected=new Set([...lowOpen,...protectedSlots(protectedLowIds,lowIds,'low')]),highProtected=new Set([...highOpen,...protectedSlots(protectedHighIds,highIds,'high')]);
  if(!Array.isArray(edits)||!edits.length)throw Error('At least one explicit nonzero low-cage edit required');
  const E={vertices:low.vertices.map(v=>v.slice()),faces:low.faces.map(f=>f.slice()),labels:low.labels.slice()},seen=new Set();let lowMax=0;
  for(const edit of edits){
    if(!edit||typeof edit.id!=='string'||!lowIds.has(edit.id)||seen.has(edit.id)||!finite3(edit.delta))throw Error('Invalid or duplicate actual low-cage edit ID');
    seen.add(edit.id);const i=lowIds.get(edit.id),d=edit.delta,m=length(d);if(lowProtected.has(i))throw Error('Edit touches protected low anchor/boundary '+edit.id);if(!(m>0&&m<=maxLowStep))throw Error('Low-cage movement exceeds authorized local small-edit bound');
    E.vertices[i]=E.vertices[i].map((x,k)=>x+d[k]);if(!finite3(E.vertices[i]))throw Error('Low-cage edit overflow');lowMax=Math.max(lowMax,m);
  }
  const lowBefore=Float64Array.from(low.vertices.flat()),lowAfter=Float64Array.from(E.vertices.flat()),lowChanged=new Set([...seen].map(id=>lowIds.get(id)));let lowTriangleCount=0,lowMinDot=1,lowMinArea=Infinity;
  for(const f of low.faces)for(let k=1;k+1<f.length;k++){
    const [a,b,c]=[f[0],f[k],f[k+1]],n=triNormal(lowBefore,a,b,c),nLen=length(n),before=nLen/2;
    if(!Number.isFinite(before)||before<minimumArea)throw Error('Invalid baseline low-cage triangle area');
    if(![a,b,c].some(x=>lowChanged.has(x)))continue;
    const m=triNormal(lowAfter,a,b,c),mLen=length(m),after=mLen/2,ratio=after/before,ndot=dot(n,m)/(nLen*mLen);
    if(!Number.isFinite(after)||!Number.isFinite(ndot)||after<minimumArea||ndot<minimumNormalDot||ratio<minimumAreaRatio||ratio>maximumAreaRatio)throw Error('Low-cage triangle violates area/normal gate');
    lowTriangleCount++;lowMinDot=Math.min(lowMinDot,ndot);lowMinArea=Math.min(lowMinArea,after);
  }
  const candidate=deterministicCageRefinement(E,levels);if(!sameFaces(candidate.faces,F))throw Error('Unexpected high topology changed');
  const Q=P.slice(),changed=new Set();let highMax=0;
  for(let i=0;i<P.length/3;i++){
    const d=sub(candidate.vertices[i],base.vertices[i]);if(!finite3(d))throw Error('Refined local delta overflow');
    for(let k=0;k<3;k++)if(d[k]!==0)Q[3*i+k]=Math.fround(P[3*i+k]+d[k]);
    if(!Q.subarray(3*i,3*i+3).every(Number.isFinite))throw Error('Actual Float32 refined delta overflow');
    const actual=length(sub(Array.from(Q.subarray(3*i,3*i+3)),Array.from(P.subarray(3*i,3*i+3))));
    if(actual===0)continue;if(highProtected.has(i))throw Error('Propagation moves protected actual high anchor/boundary '+L[i]);if(actual>maxHighStep)throw Error('Refined movement exceeds high local bound');changed.add(i);highMax=Math.max(highMax,actual);
  }
  if(!changed.size)throw Error('Edit has no actual Float32 high surface effect');
  let touched=0,minDot=1,minArea=Infinity,minRatio=Infinity,maxRatio=0;
  for(let j=0;j<I.length;j+=3){
    const [a,b,c]=I.subarray(j,j+3),n=triNormal(P,a,b,c),nLen=length(n),before=nLen/2;
    // Baseline is a real accepted surface, but malformed zero/negative
    // geometry must not be silently normalized or accepted by this tool.
    if(!Number.isFinite(before)||before<minimumArea)throw Error('Invalid baseline triangle area at '+j/3);
    if(![a,b,c].some(x=>changed.has(x)))continue;
    touched++;const m=triNormal(Q,a,b,c),mLen=length(m),after=mLen/2,ratio=after/before,ndot=dot(n,m)/(nLen*mLen);
    if(!Number.isFinite(after)||!Number.isFinite(ndot)||after<minimumArea||ndot<minimumNormalDot||ratio<minimumAreaRatio||ratio>maximumAreaRatio)throw Error('Actual refined triangle violates area/normal gate at '+j/3);
    minDot=Math.min(minDot,ndot);minArea=Math.min(minArea,after);minRatio=Math.min(minRatio,ratio);maxRatio=Math.max(maxRatio,ratio);
  }
  return {low:E,high:{positions:Q,faces:F.map(f=>f.slice()),indices:I.slice(),labels:L.slice()},report:{sourceId:identity.sourceId,labelOrigin:identity.labelOrigin,units,levels,changedLowIds:[...seen],changedHighIds:[...changed].map(i=>L[i]),changedHighVertices:changed.size,affectedTriangles:touched,affectedLowTriangles:lowTriangleCount,lowMinimumNormalDot:lowMinDot,lowMinimumArea:lowMinArea,protectedLowVertices:lowProtected.size,protectedHighVertices:highProtected.size,lowMax,highMax,minimumNormalDot:minDot,minimumArea:minArea,minimumAreaRatio:minRatio,maximumAreaRatio:maxRatio,scope:'Small fixed residual-translation candidate; no intersection, accessory, rig, material or new-expression clearance implied'}};
}
