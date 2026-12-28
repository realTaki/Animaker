import {Float32BufferAttribute,type BufferGeometry,type BufferAttribute,type InterleavedBufferAttribute} from 'three';
type Position=BufferAttribute|InterleavedBufferAttribute;
type Point2=[number,number];
type Tri={ids:number[];xy:Point2[];box:number[];z:number;dx:number;dy:number;sign:number};
const cross=(a:Point2,b:Point2,c:Point2)=>(b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0]);
function planes(g:BufferGeometry,p:Position,axes:readonly number[],sign:number):Tri[]{
 const idx=g.getIndex(),count=idx?.count??p.count,tri:Tri[]=[];
 if(count%3)throw Error('Expected triangles in shared resting chart');
 for(let k=0;k<count;k+=3){const ids=[k,k+1,k+2].map(i=>idx?idx.getX(i):i);
  const xy=ids.map(i=>[p.getComponent(i,axes[0]),p.getComponent(i,axes[1])] as Point2),z=ids.map(i=>sign*p.getComponent(i,axes[2]));
  const [a,b,c]=xy,det=cross(a,b,c),size=Math.max(...xy.map((u,i)=>Math.hypot(u[0]-xy[(i+1)%3][0],u[1]-xy[(i+1)%3][1])));
  if(!Number.isFinite(size)||!z.every(Number.isFinite))throw Error('Nonfinite chart triangle');
  if(Math.abs(det)<=1.e-12*size*size)continue; // edge-on faces have no paintable area
  const dx=((z[1]-z[0])*(c[1]-a[1])-(z[2]-z[0])*(b[1]-a[1]))/det;
  const dy=((z[2]-z[0])*(b[0]-a[0])-(z[1]-z[0])*(c[0]-a[0]))/det;
  tri.push({ids,xy,box:[Math.min(...xy.map(x=>x[0])),Math.max(...xy.map(x=>x[0])),Math.min(...xy.map(x=>x[1])),Math.max(...xy.map(x=>x[1]))],z:z[0],dx,dy,sign:Math.sign(det)});
 }return tri;
}
function intersection(a:Tri,b:Tri):Point2[]{
 let poly=a.xy;
 for(let i=0;i<3&&poly.length;i++){
  const v=b.xy[i],w=b.xy[(i+1)%3],res:Point2[]=[];
  const d=(p:Point2)=>b.sign*cross(v,w,p);
  for(let j=0;j<poly.length;j++){const p=poly[j],q=poly[(j+1)%poly.length],dp=d(p),dq=d(q);
   if(dp>=0)res.push(p);
   if((dp<0&&dq>0)||(dp>0&&dq<0)){const t=dp/(dp-dq);res.push([p[0]+t*(q[0]-p[0]),p[1]+t*(q[1]-p[1])]);}
  }poly=res;
 }return poly;
}
const at=(t:Tri,p:Point2)=>t.z+t.dx*(p[0]-t.xy[0][0])+t.dy*(p[1]-t.xy[0][1]);
/** Seat a physical stroke above a carrier in a shared rest chart. Two triangle
 * heights are linear across their clipped 2D overlap, so testing all overlap
 * corners catches intersections which vertex or centroid samples can miss.
 * Translate only along the supplied local depth axis. Equal-position duplicates
 * share a correction to avoid tearing a non-indexed brush. A too-large shift
 * is an authoring error, not permission to detach the brush. Neutral pose only.
 * Suitable for local skin/eyelid charts; not a general 3D collision solver. */
export type ChartClearance={clearance:number;maximumLift:number;axes?:readonly [number,number,number];direction?:1|-1};
function validate(cfg:ChartClearance){
 const axes=cfg.axes??[0,1,2],dir=cfg.direction??1;
 if(axes.length!==3||new Set(axes).size!==3||axes.some(a=>![0,1,2].includes(a))||![1,-1].includes(dir)||![cfg.clearance,cfg.maximumLift].every(Number.isFinite)||cfg.clearance<=0||cfg.maximumLift<cfg.clearance)throw Error('Invalid projected physical clearance');
 return {axes,dir};
}
function debts(patch:BufferGeometry,carrier:BufferGeometry,p:Position,q:Position,cfg:ChartClearance){
 const {axes,dir}=validate(cfg);
 if(!p||!q||p.itemSize!==3||q.itemSize!==3)throw Error('Expected XYZ stroke and carrier');
 const pens=planes(patch,p,axes,dir),covers=planes(carrier,q,axes,dir);
 const keys=Array.from({length:p.count},(_,i)=>[p.getX(i),p.getY(i),p.getZ(i)].join(':'));
 const raise=new Map<string,number>();let maximum=0,correctedOverlaps=0;
 for(const a of pens){let move=0;
  for(const b of covers){
   if(a.box[0]>b.box[1]||b.box[0]>a.box[1]||a.box[2]>b.box[3]||b.box[2]>a.box[3])continue;
   const poly=intersection(a,b);if(!poly.length)continue;
   const miss=Math.max(...poly.map(pt=>cfg.clearance+at(b,pt)-at(a,pt)));if(miss>0){move=Math.max(move,miss);correctedOverlaps++;}
  }
  if(move>0){maximum=Math.max(maximum,move);for(const id of a.ids)raise.set(keys[id],Math.max(move,raise.get(keys[id])??0));}
 }
 return {dz:Float64Array.from(keys,k=>raise.get(k)??0),maximum,correctedOverlaps};
}
export function seatProjectedPatch(patch:BufferGeometry,carrier:BufferGeometry,cfg:ChartClearance){
 const {axes,dir}=validate(cfg),p=patch.getAttribute('position'),q=carrier.getAttribute('position');
 const {dz,maximum,correctedOverlaps}=debts(patch,carrier,p,q,cfg);
 if(maximum>cfg.maximumLift)throw Error('Physical stroke requires more than allowed rest clearance: '+maximum);
 let raised=0;
 for(let i=0;i<p.count;i++)if(dz[i]){p.setComponent(i,axes[2],p.getComponent(i,axes[2])+dir*dz[i]);raised++;}
 if(raised){p.needsUpdate=true;if(patch.boundingBox)patch.computeBoundingBox();patch.computeBoundingSphere();}
 return {raised,maximum,correctedOverlaps};
}
/** Seat two independently authored absolute morph tracks in their COMMON local
 * chart. The ordinary glTF player linearly interpolates both shapes. Correct
 * overlap polygons at every authored key, then at intermediate samples using
 * the same weights as the player. A caller must still sweep/inspect its final
 * asset. This is not continuous collision detection. The bound is per point
 * relative to its original authored state, and failure is atomic. */
export function seatProjectedMotion(patch:BufferGeometry,carrier:BufferGeometry,cfg:ChartClearance&{substeps:number}){
 const {axes,dir}=validate(cfg),axis=axes[2];
 if(!Number.isInteger(cfg.substeps)||cfg.substeps<2||cfg.substeps>64||patch.morphTargetsRelative||carrier.morphTargetsRelative)throw Error('Expected sampled absolute morph tracks');
 const P=[patch.getAttribute('position'),...(patch.morphAttributes.position??[])],C=[carrier.getAttribute('position'),...(carrier.morphAttributes.position??[])];
 if(P.length!==C.length||P.length<2||P.some(x=>x.count!==P[0].count)||C.some(x=>x.count!==C[0].count))throw Error('Morph count mismatch');
 const adjust=P.map(p=>new Float64Array(p.count));
 const blend=(a:Position,b:Position,t:number,d?:Float64Array,e?:Float64Array)=>{
  const v=new Float32Array(3*a.count);for(let n=0;n<a.count;n++)for(let k=0;k<3;k++){
   const add=(d&&e&&k===axis)?dir*((1-t)*d[n]+t*e[n]):0;
   v[3*n+k]=(1-t)*a.getComponent(n,k)+t*b.getComponent(n,k)+add;
  }return new Float32BufferAttribute(v,3);
 };
 let correctedOverlaps=0,maximum=0;
 for(let k=0;k<P.length;k++){const v=debts(patch,carrier,P[k],C[k],cfg);adjust[k].set(v.dz);correctedOverlaps+=v.correctedOverlaps;}
 const more=P.map(p=>new Float64Array(p.count));
 for(let k=0;k<P.length-1;k++)for(let j=1;j<cfg.substeps;j++){
  const t=j/cfg.substeps,a=1-t,b=t;const pen=blend(P[k],P[k+1],t,adjust[k],adjust[k+1]),cap=blend(C[k],C[k+1],t);
  const v=debts(patch,carrier,pen,cap,cfg);correctedOverlaps+=v.correctedOverlaps;
  // Keep a stationary open stroke close to its drawing surface. This weighted
  // least-squares pair guarantees a*left+b*right >= the observed debt.
  const wl=k===0?.20:1,den=a*a*wl+b*b;
  for(let n=0;n<v.dz.length;n++)if(v.dz[n]>0){
    more[k][n]=Math.max(more[k][n],v.dz[n]*a*wl/den);
    more[k+1][n]=Math.max(more[k+1][n],v.dz[n]*b/den);
  }
 }
 let raised=0;
 for(let k=0;k<P.length;k++)for(let i=0;i<P[k].count;i++){adjust[k][i]+=more[k][i];maximum=Math.max(maximum,adjust[k][i]);}
 if(maximum>cfg.maximumLift)throw Error('Physical stroke requires more than allowed motion clearance: '+maximum);
 for(let k=0;k<P.length;k++){for(let i=0;i<P[k].count;i++)if(adjust[k][i]>0){P[k].setComponent(i,axis,P[k].getComponent(i,axis)+dir*adjust[k][i]);raised++;}P[k].needsUpdate=true;}
 if(raised){if(patch.boundingBox)patch.computeBoundingBox();patch.computeBoundingSphere();}
 return {raised,maximum,correctedOverlaps,poses:(P.length-1)*cfg.substeps+1};
}
