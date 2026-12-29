/** Editable named-rail sheet, inspired by MIT-0 hair-from-video geo.sheet,
 * geo.ring, and build.decimate, exact source pin ee88a21d40c3ab304bf0fdc4224425c26cc5086f.
 * https://github.com/tonakaitaberu/hair-from-video/tree/ee88a21d40c3ab304bf0fdc4224425c26cc5086f
 * No camera, segmentation, fitting, automatic unknown-depth completion,
 * role geometry, material/skin/UV default, or physical self-contact guarantee.
 */
import {ruledPoint} from './surface-math.mjs';
import {ridgeEnvelope} from './brush-math.mjs';
const ok=x=>typeof x==='number'&&Number.isFinite(x);
const fail=s=>{throw new RangeError(s)};
const v3=p=>Array.isArray(p)&&p.length===3&&p.every(ok);
const sub=(a,b)=>a.map((x,i)=>x-b[i]), add=(a,b)=>a.map((x,i)=>x+b[i]);
const scale=(a,s)=>a.map(x=>x*s), mix=(a,b,t)=>a.map((x,i)=>(1-t)*x+t*b[i]);
const dot=(a,b)=>a.reduce((z,x,i)=>z+x*b[i],0);
const cross=(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];
const len=a=>Math.hypot(...a);
const unit=a=>{const d=len(a);if(!(d>0)||!ok(d))fail('Undefined section direction');return scale(a,1/d)};
const eq=(a,b)=>a.length===b.length&&a.every((x,i)=>x===b[i]);
const statusSet=new Set(['observed','authored','inferred','unknown']);
function roster(v,name,min=2){
  if(!Array.isArray(v)||v.length<min||v[0]!==0||v.at(-1)!==1||
    !v.every((x,i)=>ok(x)&&x>=0&&x<=1&&(!i||x>v[i-1])))fail('Invalid '+name+' station roster [0..1]');
  return v;
}
function rowTable(rows,name,valid){
  if(!Array.isArray(rows)||!rows.every(r=>Array.isArray(r)&&r.length===2&&valid(r[1])))fail('Invalid '+name+' rows');
  roster(rows.map(r=>r[0]),name);
  return rows;
}
function interp(rows,t,blend){
  if(!ok(t)||t<0||t>1)fail('Station outside [0,1]');
  const i=rows.findIndex(r=>r[0]>=t);
  if(rows[i][0]===t)return rows[i][1];
  const a=rows[i-1],b=rows[i];
  return blend(a[1],b[1],(t-a[0])/(b[0]-a[0]));
}

/** Validate named physical rail table, each array row is
 * [t, [x,y,z] or null, "observed"|"authored"|"inferred"|"unknown"].
 * observed = independently certified physical point; authored = deliberate
 * construction; inferred = explicit prior or image-derived depth estimate;
 * unknown = null. The caller can attach source IDs externally. No implicit
 * extrapolation or substitution of missing rails. Coordinates in caller units.
 */
export function namedRailTable(raw){
  if(!raw||typeof raw!=='object'||Array.isArray(raw))fail('Named rail table object required');
  const out=Object.create(null);
  for(const [name,rows] of Object.entries(raw)){
    if(!name||!Array.isArray(rows)||!rows.every(r=>Array.isArray(r)&&r.length===3&&statusSet.has(r[2])&&
       (r[2]==='unknown'?r[1]===null:v3(r[1]))))fail('Invalid named rail '+name);
    roster(rows.map(r=>r[0]),name);
    out[name]=rows.map(([t,p,s])=>[t,p===null?null:p.slice(),s]);
  }
  if(!Object.keys(out).length)fail('No named rails');
  return out;
}
function get(table,name){
  if(!Object.hasOwn(table,name))fail('Missing named rail '+name);
  return table[name];
}
export function commonRailStations(table,names,extra=[]){
  if(!Array.isArray(names)||!names.length||!Array.isArray(extra)||!extra.every(x=>ok(x)&&x>=0&&x<=1))fail('Invalid common station request');
  return [...new Set([...names.flatMap(n=>get(table,n).map(r=>r[0])),...extra])].sort((a,b)=>a-b);
}
function sample(rows,t,allowInferred){
  if(!ok(t)||t<0||t>1)fail('Station outside [0,1]');
  const i=rows.findIndex(r=>r[0]>=t);
  const a=rows[i][0]===t?rows[i]:rows[i-1],b=rows[i];
  const states=[...new Set([a[2],b[2]])],exact=a===b;
  const qualified=!states.includes('unknown')&&(allowInferred||!states.includes('inferred'));
  if(!qualified)return {t,qualified:false,point:null,states,interpolated:!exact};
  return {t,qualified:true,point:exact?a[1].slice():mix(a[1],b[1],(t-a[0])/(b[0]-a[0])),states,interpolated:!exact};
}
export function sampleNamedRail(table,name,t,{allowInferred=false}={}){
  return sample(get(table,name),t,allowInferred);
}
function scalar(x,name,range=(v=>ok(v)&&v>=0)){
  if(range(x))return ()=>x;
  const rows=rowTable(x,name,range);
  return t=>interp(rows,t,(a,b,w)=>(1-w)*a+w*b);
}
function vector(x,name){
  if(v3(x)&&len(x)>0)return ()=>unit(x);
  const rows=rowTable(x,name,p=>v3(p)&&len(p)>0);
  return t=>unit(interp(rows,t,mix));
}
function profile(x,name){
  if(x===undefined)return u=>ridgeEnvelope(2*u-1,0,1);
  const r=rowTable(x,name,v=>ok(v)&&v>=0&&v<=1);
  if(r[0][1]!==0||r.at(-1)[1]!==0)fail(name+' must vanish exactly at named side rails');
  return u=>interp(r,u,(a,b,t)=>(1-t)*a+t*b);
}
const DEFAULT_U=[0,.25,.5,.75,1];

/** Paired rail sheet grids. Shared edge is precisely the same named rail at
 * the same t values. Each section blends the two rails and adds explicitly
 * bounded/authored independent front/back depth along caller section direction.
 * Roof profiles are normalized [u,value] tables, e.g. 0,.75,1,.75,0; default
 * profile uses existing parabolic ridge envelope. Physical heights are constants
 * or [t,value] tables, not silently derived from observed width. Optional max
 * total depth/width and longitudinal height slope limits fail, never clamp.
 * Use a constant or [t,xyz] direction table for sectionDirection; otherwise
 * derive a section normal from center tangent and width, oriented by outwardHint.
 * All requested unknown stations abstain, no fitted/filled surface.
 */
export function pairedSheetGrid(table,{
  left,right,stations,frontU=DEFAULT_U,backU=DEFAULT_U,frontHeight=0,backDepth=0,
  frontProfile,backProfile,sectionDirection,outwardHint,
  maxDepthToWidth,maxHeightSlope,allowInferred=false
}={}){
  if(left===right)fail('Distinct named side rails required');
  const t=roster(stations??commonRailStations(table,[left,right]),'shared');
  const fu=roster(frontU,'front across',3),bu=roster(backU,'back across',3);
  const fH=scalar(frontHeight,'front height'),bH=scalar(backDepth,'back depth');
  const fP=profile(frontProfile,'front roof shape'),bP=profile(backProfile,'back roof shape');
  const sections=sectionDirection===undefined?null:vector(sectionDirection,'section direction');
  const hints=outwardHint===undefined?null:vector(outwardHint,'outward hint');
  if(!sections&&!hints)fail('Explicit section direction or outward hint required');
  if(maxDepthToWidth!==undefined&&(!ok(maxDepthToWidth)||maxDepthToWidth<=0))fail('Invalid width/depth bound');
  if(maxHeightSlope!==undefined&&(!ok(maxHeightSlope)||maxHeightSlope<0))fail('Invalid height slope bound');
  const a=t.map(x=>sampleNamedRail(table,left,x,{allowInferred})),b=t.map(x=>sampleNamedRail(table,right,x,{allowInferred}));
  const missing=t.flatMap((x,i)=>[...(!a[i].qualified?[{rail:left,...a[i]}]:[]),...(!b[i].qualified?[{rail:right,...b[i]}]:[])]);
  if(missing.length)return {status:'unqualified',reason:'unknown_or_disallowed_inferred_rail',stations:t.slice(),missing};
  const A=a.map(r=>r.point),B=b.map(r=>r.point),C=A.map((p,i)=>mix(p,B[i],.5));
  const widths=A.map((p,i)=>len(sub(B[i],p))),h=t.map(fH),d=t.map(bH);
  // Only genuine shared end apex may collapse; a rail crossing or zero-width
  // interior station is not a valid closed sheet.
  for(let i=0;i<t.length;i++){
    if(!(widths[i]>0)&&(!(i===0||i===t.length-1)||h[i]!==0||d[i]!==0))fail('Collapsed non-apex section');
    if(maxDepthToWidth!==undefined&&h[i]+d[i]>maxDepthToWidth*widths[i]+1e-15)fail('Physical depth/width bound exceeded');
    if(i>0){
      const ds=len(sub(C[i],C[i-1]));if(!(ds>0))fail('Repeated center station');
      if(maxHeightSlope!==undefined&&Math.max(Math.abs(h[i]-h[i-1]),Math.abs(d[i]-d[i-1]))>maxHeightSlope*ds+1e-15)fail('Physical height slope bound exceeded');
    }
  }
  const normals=Array(t.length);
  for(let i=0;i<t.length;i++){
    if(!widths[i])continue; // true apex position is independent of section direction
    const w=unit(sub(B[i],A[i]));
    const tang=unit(sub(C[Math.min(t.length-1,i+1)],C[Math.max(0,i-1)]));
    let n;
    if(sections){
      n=sections(t[i]);
      if(Math.abs(dot(cross(w,n),tang))<1e-7)fail('Explicit section is degenerate relative to longitudinal direction');
      if(hints&&dot(n,hints(t[i]))<=0)fail('Section direction disagrees with outward hint');
    }else{
      n=unit(cross(tang,w));const z=dot(n,hints(t[i]));
      if(Math.abs(z)<1e-6)fail('Ambiguous rail-derived outward direction');
      if(z<0)n=scale(n,-1);
    }
    if(i&&normals[i-1]&&dot(n,normals[i-1])<=0)fail('Inverted section direction between adjacent stations');
    normals[i]=n;
  }
  for(let i=0;i<t.length;i++)if(!normals[i])normals[i]=normals[i===0?1:i-1];
  if(normals.some(n=>!n))fail('No defined section directions');
  function surface(i,uu,height,pp){
    // Validated shared end apex: copy the one physical point exactly.
    // An algebraic blend of equal decimal endpoints can differ by one ULP.
    if(eq(A[i],B[i]))return uu.map(()=>A[i].slice());
    const row=uu.map(u=>u===0?A[i].slice():u===1?B[i].slice():
      add(ruledPoint(()=>A[i],()=>B[i],t[i],u),scale(normals[i],height*pp(u))));
    return row;
  }
  const front=t.map((_,i)=>surface(i,fu,h[i],fP)),back=t.map((_,i)=>surface(i,bu,-d[i],bP));
  return {status:'qualified',left,right,stations:t.slice(),frontU:fu.slice(),backU:bu.slice(),
          front,back,widths,frontHeight:h,backDepth:d,sectionDirections:normals,
          railSamples:{left:a,right:b},scope:'C0 exact paired side boundaries, not G1 or visibility/shape guarantee'};
}

/** Convert qualified two-sided grids to a closed ring solid. Front/back edges
 * are shared once, no repeated collapsed rings; true zero-width end is one
 * point. Finite end caps use explicit 3D centers or per-ring average.
 * Outputs original P/F array data, outward signed volume and station/rail index
 * mapping. Optional matchedDiagonals uses the same physical across-u cell
 * diagonal on front/back, opposite winding, only for equal u rosters and
 * regular finite end-capped rings. No automatic resampling or shape guarantee.
 * Checks finite/nonzero faces; caller must test nonmanifold and strict
 * self/contact with actual context, attributes/native export separately.
 */
export function closedPairedSheet(grid,{capCenters={},matchedDiagonals=false}={}){
  if(grid?.status!=='qualified')fail('Qualified paired grid required before mesh');
  if(typeof matchedDiagonals!=='boolean')fail('matchedDiagonals must be boolean');
  const t=grid.stations,front=grid.front,back=grid.back,W=grid.frontU.length+grid.backU.length-2;
  if(t.length<2||front.length!==t.length||back.length!==t.length||W<4)fail('Invalid paired grid');
  if(matchedDiagonals){
    roster(grid.frontU,'matched across',3);
    if(!eq(grid.frontU,grid.backU))fail('Matched diagonals require exactly equal front/back u rosters');
  }
  const P=[],F=[],rings=[],rails={left:[],right:[]};
  for(let i=0;i<t.length;i++){
    const a=front[i],b=back[i];
    if(a.length!==grid.frontU.length||b.length!==grid.backU.length||![...a,...b].every(v3)||
       !eq(a[0],b[0])||!eq(a.at(-1),b.at(-1)))fail('Front/back physical side boundaries disagree');
    const id=P.length,w=len(sub(a.at(-1),a[0]));
    if(w===0){
      if(matchedDiagonals)fail('Matched diagonals require regular finite rings, not a collapsed endpoint');
      if((i!==0&&i!==t.length-1)||![...a,...b].every(p=>eq(p,a[0])))fail('Invalid collapsed sheet station');
      P.push(a[0].slice());rings.push([id]);rails.left.push(id);rails.right.push(id);
    }else{
      if(!(grid.frontHeight[i]+grid.backDepth[i]>0))fail('Non-apex closed cross section needs physical thickness');
      const row=[...a,...b.slice(1,-1).reverse()];
      if(row.length!==W||new Set(row.map(p=>p.join(','))).size!==W)fail('Repeated vertices within solid cross section');
      const origin=row[0];let area=[0,0,0];
      for(let j=0;j<W;j++)area=add(area,cross(sub(row[j],origin),sub(row[(j+1)%W],origin)));
      if(!(len(area)>0))fail('Zero-area solid cross section');
      P.push(...row.map(p=>p.slice()));rings.push(row.map((_,j)=>id+j));
      rails.left.push(id);rails.right.push(id+a.length-1);
    }
  }
  for(let i=0;i<rings.length-1;i++){
    const a=rings[i],b=rings[i+1];
    if(matchedDiagonals){
      // Ring order is front increasing u, back decreasing u. Index both
      // surfaces by the same physical across-u coordinate before choosing
      // the diagonal. Front and back face winding remains opposite.
      const n=grid.frontU.length,backIndex=(r,k)=>k===0?r[0]:k===n-1?r[n-1]:r[W-k];
      for(let k=0;k<n-1;k++){
        const f0=a[k],f1=a[k+1],f2=b[k],f3=b[k+1];
        const b0=backIndex(a,k),b1=backIndex(a,k+1),b2=backIndex(b,k),b3=backIndex(b,k+1);
        F.push([f0,f1,f2],[f1,f3,f2],[b0,b2,b1],[b1,b2,b3]);
      }
      continue;
    }
    for(let j=0;j<W;j++){
      const k=(j+1)%W;
      if(a.length===1&&b.length===1)fail('Adjacent collapsed endpoints');
      if(a.length===1)F.push([a[0],b[k],b[j]]);
      else if(b.length===1)F.push([a[j],a[k],b[0]]);
      else F.push([a[j],a[k],b[j]],[a[k],b[k],b[j]]);
    }
  }
  for(const [name,i] of [['root',0],['tip',rings.length-1]]){
    const q=rings[i];if(q.length===1)continue;
    const c=capCenters[name]??scale(q.reduce((a,j)=>add(a,P[j]),[0,0,0]),1/q.length);
    if(!v3(c))fail('Invalid finite end-cap center');
    const k=P.length;P.push(c.slice());
    for(let j=0;j<W;j++){
      const jj=(j+1)%W;F.push(i===0?[k,q[jj],q[j]]:[k,q[j],q[jj]]);
    }
  }
  let vol=0;const origin=P[0];
  for(const f of F){
    const [a,b,c]=f.map(i=>sub(P[i],origin));
    if(!(len(cross(sub(b,a),sub(c,a)))>0))fail('Zero area face in closed paired sheet');
    vol+=dot(a,cross(b,c))/6;
  }
  if(!ok(vol)||vol===0)fail('Zero or invalid closed signed volume');
  if(vol<0)for(const f of F)[f[1],f[2]]=[f[2],f[1]];
  return {P,F,signedVolume:Math.abs(vol),rings,railIndices:rails};
}

/** Common longitudinal row simplification adapted from upstream build.decimate.
 * Uses actual t spacing and maximum Euclidean sample deviation over all columns
 * of all supplied front/back grids. Preserves required station indices and
 * endpoints; same retained rows on neighboring sheets prevent C0 gaps. No
 * assertion between original sample rows, on triangulated surface interiors,
 * hidden geometry, physical clearance or UV/native-skin preservation.
 */
export function selectCommonSheetRows(grids,{tolerance,required=[]}={}){
  if(!Array.isArray(grids)||!grids.length||grids.some(g=>g.status!=='qualified')||
     !ok(tolerance)||tolerance<0||!Array.isArray(required))fail('Qualified grids and physical row tolerance required');
  const t=grids[0].stations,n=t.length;
  if(grids.some(g=>!eq(g.stations,t)||g.stations.length!==n))fail('Same shared station parameters required');
  if(!required.every(i=>Number.isInteger(i)&&i>=0&&i<n))fail('Invalid required station IDs');
  const S=Array.from({length:n},(_,i)=>grids.flatMap(g=>[...g.front[i],...g.back[i]]));
  const deviation=(a,b,i)=>S[i].reduce((d,p,j)=>Math.max(d,len(sub(p,mix(S[a][j],S[b][j],(t[i]-t[a])/(t[b]-t[a]))))),0);
  const keep=new Set([0,n-1,...required]);const initial=[...keep].sort((a,b)=>a-b),stack=initial.slice(1).map((b,i)=>[initial[i],b]);
  while(stack.length){
    const [a,b]=stack.pop();if(b-a<2)continue;
    let worst=-1,where=-1;
    for(let i=a+1;i<b;i++){const x=deviation(a,b,i);if(x>worst){worst=x;where=i}}
    if(worst>tolerance){keep.add(where);stack.push([a,where],[where,b])}
  }
  const indices=[...keep].sort((a,b)=>a-b);let max=0;
  for(let j=0;j<indices.length-1;j++)for(let i=indices[j]+1;i<indices[j+1];i++)max=Math.max(max,deviation(indices[j],indices[j+1],i));
  return {indices,stations:indices.map(i=>t[i]),maxOriginalSampleDeviation:max,tolerance};
}
