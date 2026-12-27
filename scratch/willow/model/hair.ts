import * as T from 'three';
import {sweptRibbon,sweptRibbonData} from '../../../base/neutral-study/swept-ribbon.mjs';
import {mapUnboundRestGroup} from '../../../base/neutral-study/rest-coordinate-map.mjs';
import {projectedSampler} from '../../../base/neutral-study/projected-anchor.mjs';
import {shell,table} from '../../../base/model/form';
import {cowlick,longLocks,innerLocks,fitNearRearGroom,willowFringe,willowRootInlay,willowLeftEarTuck,type WillowHairLock,type Rails} from '../profile/hair';
const fill=(color:number)=>new T.MeshStandardMaterial({color,roughness:1,side:T.DoubleSide});
/** The physical crown and coiffure are independent of the skin cage and
 * camera. All leaf guides in character profile are ordinary 3D landmarks. */
const smooth=(lo:number,hi:number,v:number)=>{const t=Math.max(0,Math.min(1,(v-lo)/(hi-lo)));return t*t*(3-2*t)};
// Physical front/side/back depth measured on the actual pre-scale cranium.
// Root overlap is retained under the cap; exposed lengths no longer traverse
// the cheek skin. Shift the guide-pair together, not the generated vertices,
// preserving the shared sweep's closed ring orientation and topology.
function fitHairGuides(lock:WillowHairLock,skin:T.BufferGeometry){
 const rows=lock.rails.map(row=>row.map(p=>[...p])) as Rails;
 const cheek=lock.name.startsWith('Front cheek lock'),drape=lock.name.startsWith('Front drape lock'),tucked=drape&&lock.normal[0]>0;
 if(cheek){const a=rows[0],b=rows[1];rows.splice(1,0,a.map((v,i)=>v.map((x,j)=>.47*x+.53*b[i][j])) as any);}
 const isSide=/temple rim|Front cheek lock/.test(lock.name)||tucked,isBack=/Back curling|Inner layered|Long side curl/.test(lock.name);
 const sign=isSide?(lock.normal[0]<0?-1:1):isBack?-1:1;
 const axes=isSide?[2,1,0]:[0,1,2],depth=projectedSampler(skin,axes,sign,64);
 for(let i=1;i<rows.length;i++){
  const row=rows[i],center=row[0].map((v,j)=>(v+row[1][j])*.5),y=center[1];
  if(y<1.465||y>1.662)continue;
  const width=Math.hypot(...row[0].map((v,j)=>v-row[1][j]))/2;
  const clearance=Math.min(lock.depth,width*.55)+(cheek?.004:tucked?.007:drape?.017:.0035);
  let shift=0;
  for(let k=0;k<=8;k++){
   const p=row[0].map((v,j)=>v+(row[1][j]-v)*k/8),observed=depth(p[axes[0]],p[axes[1]]);
   if(observed!==null)shift=Math.max(shift,sign*(observed-p[axes[2]])+clearance);
  }
  // Rise smoothly from a physically attached crown, not detached bangs.
  shift*=1-smooth(cheek?1.643:1.626,1.662,y);
  shift=Math.min(cheek||tucked?.024:.075,shift);for(const p of row)p[axes[2]]+=sign*shift;
 }
 return rows;
}
export function buildHair(skin?:T.BufferGeometry){
 const h=new T.Group();h.name='Willow hair';
 // The crown is a real closed-edge shell. Its scalp-facing inner side
 // lies below the outer fringe roots instead of an uncovered strip.
 const pos:number[]=[],uv:number[]=[],idx:number[]=[],n=120,m=40;
 // The original separate steep fringe ends could intersect visually into
 // cardboard-like chips. Sculpt the same hairline as one connected closed
 // crown, with six independently parameterized soft curved crest channels.
 // One physical continuous front surface, not a painted patch or billboard.
 const frontTips=willowFringe.tipDepth;
 const tip=(a:number)=>{for(let i=1;i<frontTips.length;i++)if(a<frontTips[i][0]){const lo=frontTips[i-1],hi=frontTips[i],u=smooth(lo[0],hi[0],a);return lo[1]+(hi[1]-lo[1])*u;}return 0;};
 const capAt=(az:number,t:number,offset=0)=>{
  const a0=Math.atan2(Math.sin(az),Math.cos(az)),c=Math.cos(a0),front=smooth(.04,.62,c);
  const irregular=tip(a0);
  const end=1.58+.40*(1-c)/2-.36*Math.max(c,0)+front*(.362+irregular);
  const p=end*t,a=a0+front*Math.sin(Math.PI*t)*(.11+.10*Math.sin(a0*2)-.05*Math.cos(a0*4));
  // The same attached crest guides sculpt shallow furrows into the single
  // connected crown itself. The inner wall follows the same deformation,
  // preserving shell thickness; no detached swept fragments at the tip.
  let grooves=0;
  for(const line of willowFringe.strokes){if(t<=line.start||t>=line.end)continue;
   const u=(t-line.start)/(line.end-line.start),mid=T.MathUtils.lerp(line.a,line.b,u)+line.curve*Math.sin(Math.PI*u);
   const dist=Math.atan2(Math.sin(a0-mid),Math.cos(a0-mid)),w=Math.sin(Math.PI*u);
   grooves+=w*(-.00115*Math.exp(-Math.pow(dist/.044,2))+.00055*Math.exp(-Math.pow((dist-.075)/.055,2)));
  }
  const flute=(.0008*Math.cos(7*a+.25*Math.cos(p*2))+.0018*front*Math.cos(10*a0+.5)*Math.sin(p)+front*grooves)*Math.sin(p);
  return new T.Vector3((.117+flute-offset)*Math.sin(p)*Math.sin(a),1.608+(.127-offset)*Math.cos(p),-.006+(.135+flute-offset)*Math.sin(p)*Math.cos(a));
 };
 // Two nested caps share the same angular guide and connected hairline rim.
 for(let layer=0;layer<2;layer++){
  const start=pos.length/3,offset=layer*.004;
  pos.push(0,1.608+.127-offset,-.006);uv.push(.5,0);
  for(let j=1;j<=m;j++)for(let i=0;i<n;i++){
   pos.push(...capAt(-Math.PI*2*i/n,j/m,offset).toArray());
   uv.push(i/n,j/m);
  }
  const tri=(a:number,b:number,c:number)=>{if(layer)idx.push(a,c,b);else idx.push(a,b,c)};
  for(let i=0;i<n;i++)tri(start,start+1+(i+1)%n,start+1+i);
  for(let j=0;j<m-1;j++)for(let i=0;i<n;i++){const a=start+1+j*n+i,b=start+1+j*n+(i+1)%n,c=a+n,d=b+n;tri(a,b,c);tri(b,d,c);}
 }
 const second=1+n*m,rim=1+(m-1)*n;
 for(let i=0;i<n;i++){const a=rim+i,b=rim+(i+1)%n,c=a+second,d=b+second;idx.push(a,b,c,b,d,c);}
 const cg=new T.BufferGeometry();cg.setAttribute('position',new T.Float32BufferAttribute(pos,3));cg.setAttribute('uv',new T.Float32BufferAttribute(uv,2));cg.setIndex(idx);cg.computeVertexNormals();
 const crown=new T.Mesh(cg,fill(0xf4e6c5));crown.name='Cream crown';h.add(crown);
 const inner=shell(72,32,(u,v)=>{
  const cut=1.14+.76*(1-smooth(.46,.86,v))+.39*smooth(.68,.84,v)*(1-smooth(.94,1,v)),a=cut+(2*Math.PI-2*cut)*u, side=Math.abs(Math.sin(a)), back=(1-Math.cos(a))/2;
  const support=.016*smooth(.60,.78,v)*(1-smooth(.88,1,v));
  const x=table([[0,.162],[.24,.164],[.52,.140],[.76,.107],[1,.083]],v,1)+support;
  const z=table([[0,.169],[.24,.158],[.52,.124],[.76,.126],[1,.100]],v,1)+support;
  const flutter=.013*Math.sin(v*6+2*a)*Math.sin(Math.PI*v);
  const y=1.105+(.038*Math.cos(4*a+.4)+.024*Math.sin(7*a-.9))*(1-v)*(1-v)+.545*v-.025*Math.sin(Math.PI*v)*side;
  return new T.Vector3((x+flutter)*Math.sin(a),y,-.006+(z+flutter)*Math.cos(a)-(.080+.048*side*side)*(1-smooth(.40,.81,v)));
 },.016,false);
 const gi=new T.BufferGeometry();gi.setAttribute('position',new T.Float32BufferAttribute(inner.position,3));gi.setAttribute('normal',new T.Float32BufferAttribute(inner.normal,3));gi.setAttribute('uv',new T.Float32BufferAttribute(inner.uv,2));gi.setIndex(inner.index);const innerMesh=new T.Mesh(gi,fill(0xefdcba));innerMesh.name='Inner scalp curtain';h.add(innerMesh);
 const ink=new T.MeshBasicMaterial({color:0x5d4937,side:T.DoubleSide});
 // Draw narrow tapered physical ribbons on the same crowned surface.
 // Their coordinates remain the same for every camera and fixed Head pose.
 for(const [i,guide] of willowFringe.strokes.entries()){
   const p:number[]=[],uv:number[]=[],ix:number[]=[];
   for(let j=0;j<=48;j++){
    const u=j/48,t=T.MathUtils.lerp(guide.start,guide.end,u),az=T.MathUtils.lerp(guide.a,guide.b,u)+guide.curve*Math.sin(Math.PI*u),d=Math.max(.0007,guide.width*Math.sin(Math.PI*u)**.78);
    for(const q of [az-d,az+d]){p.push(...capAt(q,t,-.0018).toArray());uv.push(q/(2*Math.PI),t);}
    if(j){const a=2*(j-1);ix.push(a,a+1,a+2,a+1,a+3,a+2);}
   }
   const g=new T.BufferGeometry();g.setAttribute('position',new T.Float32BufferAttribute(p,3));g.setAttribute('uv',new T.Float32BufferAttribute(uv,2));g.setIndex(ix);g.computeVertexNormals();
   const line=new T.Mesh(g,ink);line.name='Cream crown sculpted fringe ink '+i;h.add(line);
 }

 // Small hand-drawn highlights ride the same sculpted actual surface.
 // They are real tapered material ribbons and stay fixed in every view.
 const glint=new T.MeshBasicMaterial({color:0xfff2d7,side:T.DoubleSide});
 for(const [i,guide] of willowFringe.glints.entries()){
  const p:number[]=[],uv:number[]=[],ix:number[]=[];
  for(let j=0;j<=26;j++){
   const u=j/26,t=T.MathUtils.lerp(guide.start,guide.end,u),az=T.MathUtils.lerp(guide.a,guide.b,u)+guide.curve*Math.sin(Math.PI*u),d=Math.max(.0006,guide.width*Math.sin(Math.PI*u)**.66);
   for(const q of [az-d,az+d]){p.push(...capAt(q,t,-.0018).toArray());uv.push(q/(2*Math.PI),t);}
   if(j){const a=2*(j-1);ix.push(a,a+1,a+2,a+1,a+3,a+2);}
  }
  const g=new T.BufferGeometry();g.setAttribute('position',new T.Float32BufferAttribute(p,3));g.setAttribute('uv',new T.Float32BufferAttribute(uv,2));g.setIndex(ix);g.computeVertexNormals();
  const m=new T.Mesh(g,glint);m.name='Cream crown physical glint '+i;h.add(m);
 }
 // The original source separates clumps with a few warm ink strands, not a
 // noisy surface texture. A second short tapered stroke rides the actual
 // visible sweep section. It uses the same longitudinal UV for armature
 // binding, so the line sways with the leaf instead of sliding on it.
 for(const k of [...innerLocks,...longLocks,cowlick]){
  const rows=skin?fitHairGuides(k,skin):k.rails,lock=sweptRibbon(k.name,rows,k.normal,fill(k.color),{depth:k.depth,ink,edge:k.edge});h.add(lock);
  if(k.name.startsWith('Inner layered lock')||k.name==='Spring cowlick'||k.name==='Central narrow fringe')continue;
  const d=sweptRibbonData(rows,k.normal,{depth:k.depth}),p:number[]=[],uv:number[]=[],ix:number[]=[];
  const short=/fringe|temple|Front cheek/.test(k.name)||(k.name.startsWith('Front drape lock')&&k.normal[0]>0),from=short?11:10,to=short?48:47;
  const theta=k.edge==='left'?2.17:.97;
  for(let j=from;j<=to;j++){
   const s=d.sections[j],mid=theta+.24*Math.sin((j-from)/(to-from)*Math.PI),r=Math.sin(Math.PI*(j-from)/(to-from));
   const a=Math.max(.002,Math.min(.055,.00115/Math.max(s.halfWidth,s.halfThickness)*r)),epsilon=Math.min(.0016,s.halfThickness*.48);
   const c=new T.Vector3(...s.center),u=new T.Vector3(...s.side),n=new T.Vector3(...s.normal);
   for(const t of [mid-a,mid+a]){const q=c.clone().addScaledVector(u,(s.halfWidth+epsilon)*Math.cos(t)).addScaledVector(n,(s.halfThickness+epsilon)*Math.sin(t));p.push(...q.toArray());uv.push(t/(2*Math.PI),j/56);}
   if(j>from){const a=2*(j-from-1);ix.push(a,a+1,a+2,a+1,a+3,a+2);}
  }
  const g=new T.BufferGeometry();g.setAttribute('position',new T.Float32BufferAttribute(p,3));g.setAttribute('uv',new T.Float32BufferAttribute(uv,2));g.setIndex(ix);g.computeVertexNormals();const line=new T.Mesh(g,ink);line.name=k.name+' strand ink';lock.add(line);
  // Physical closed loft and both authored ink ribbons retain exactly the
  // same station and section transform. Only the pinned attachment tapers.
  // No change to a guide's arc length, topology, free tail or camera.
  if(['Back curling curtain 0','Back curling curtain 6','Long side curl 1','Front drape lock -1'].includes(k.name)){
   lock.traverse(o=>{
    if(!(o instanceof T.Mesh))return;
    const p=o.geometry.getAttribute('position'),u=o.geometry.getAttribute('uv');
    const solid=o.name===k.name+' solid',parting=o.name===k.name+' parting ink',strand=o.name===k.name+' strand ink';
    if(d.sections.length!==57||!(solid||parting||strand)||
      (solid&&(p.count!==57*22+2||!u||u.count!==p.count))||
      (parting&&p.count!==110)||(strand&&(p.count!==2*(to-from+1)||!u||u.count!==p.count)))throw Error('Unexpected root taper station correspondence: '+o.name);
    let changed=false;
    for(let i=0;i<p.count;i++){
     const j=solid?(i<57*22?Math.floor(i/22):i===57*22?0:56):
       parting?1+Math.floor(i/2):from+Math.floor(i/2);
     if(u&&Math.abs(u.getY(i)-j/56)>1e-6)throw Error('Actual longitudinal root UV differs from section '+j);
     const t=j/56;
     const c=d.sections[j].center,x=p.getX(i),y=p.getY(i),z=p.getZ(i);
     if(k.name==='Front drape lock -1'){
      const q=willowLeftEarTuck(t);if(q.radius===1&&q.dx===0&&q.dz===0)continue;
      p.setXYZ(i,c[0]+q.radius*(x-c[0])+q.dx,c[1]+q.radius*(y-c[1]),c[2]+q.radius*(z-c[2])+q.dz);changed=true;continue;
     }
     const q=willowRootInlay(k.name,t);if(q.radius===1&&q.recess===0)continue;
     // Radial center shift only towards the skull, preserve local contour
     // and fixed cross-section plane; ink is scaled with its solid.
     p.setXYZ(i,c[0]+q.radius*(x-c[0])-q.recess*c[0],c[1]+q.radius*(y-c[1]),
       c[2]+q.radius*(z-c[2])-q.recess*(c[2]+.006));
     changed=true;
    }
    if(changed){p.needsUpdate=true;o.geometry.computeVertexNormals();o.geometry.normalizeNormals();}
   });
  }

 }
 // One common fixed rest-coordinate map on every physical hair surface and detail, before their anatomical armature is attached.
 mapUnboundRestGroup(h,fitNearRearGroom);
 return h;
}
