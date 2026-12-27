import * as T from 'three';
import {sweptRibbon,sweptRibbonData} from '../../../base/neutral-study/swept-ribbon.mjs';
import {projectedSampler} from '../../../base/neutral-study/projected-anchor.mjs';
import {shell,table} from '../../../base/model/form';
import {fringe,longLocks,innerLocks,type WillowHairLock,type Rails} from '../profile/hair';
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
 const cheek=lock.name.startsWith('Front cheek lock');
 if(cheek){const a=rows[0],b=rows[1];rows.splice(1,0,a.map((v,i)=>v.map((x,j)=>.47*x+.53*b[i][j])) as any);}
 const isSide=/Long side curl|temple rim/.test(lock.name),isBack=/Back curling|Inner layered/.test(lock.name);
 const sign=isSide?(lock.normal[0]<0?-1:1):isBack?-1:1;
 const axes=isSide?[2,1,0]:[0,1,2],depth=projectedSampler(skin,axes,sign,64);
 for(let i=1;i<rows.length;i++){
  const row=rows[i],center=row[0].map((v,j)=>(v+row[1][j])*.5),y=center[1];
  if(y<1.465||y>1.662)continue;
  const width=Math.hypot(...row[0].map((v,j)=>v-row[1][j]))/2;
  const clearance=Math.min(lock.depth,width*.55)+(cheek?.012:.0035);
  let shift=0;
  for(let k=0;k<=8;k++){
   const p=row[0].map((v,j)=>v+(row[1][j]-v)*k/8),observed=depth(p[axes[0]],p[axes[1]]);
   if(observed!==null)shift=Math.max(shift,sign*(observed-p[axes[2]])+clearance);
  }
  // Rise smoothly from a physically attached crown, not detached bangs.
  shift*=1-smooth(cheek?1.643:1.626,1.662,y);
  shift=Math.min(.075,shift);for(const p of row)p[axes[2]]+=sign*shift;
 }
 // A guide endpoint estimate alone misses the rotated section. Re-evaluate
 // actual generated transverse-ring vertices on the exposed cheek, then
 // adjust nearby *guide coordinates* and rebuild the closed sweep. Never
 // move the finalized mesh by view or flatten its physical hair thickness.
 if(cheek){
  for(let pass=0;pass<4;pass++){
   const solid=sweptRibbonData(rows,lock.normal,{depth:lock.depth}),delta=rows.map(()=>0);
   const centers=rows.map(r=>(r[0][1]+r[1][1])*.5);
   for(const p of solid.vertices){
    const [x,y,z]=p;if(y<1.482||y>1.620||Math.abs(x)>.101||z<.020)continue;
    const face=depth(x,y);if(face===null)continue;
    const need=face+.003-z;if(need<=0)continue;
    let nearest=1;for(let i=2;i<rows.length;i++)if(Math.abs(centers[i]-y)<Math.abs(centers[nearest]-y))nearest=i;
    const next=Math.min(rows.length-1,nearest+1),prev=Math.max(1,nearest-1);
    delta[nearest]=Math.max(delta[nearest],need*.85);delta[prev]=Math.max(delta[prev],need*.50);delta[next]=Math.max(delta[next],need*.40);
   }
   if(Math.max(...delta)<.0001)break;
   for(let i=1;i<rows.length;i++)if(centers[i]>1.440&&centers[i]<1.640)for(const p of rows[i])p[2]+=Math.min(.025,delta[i]);
  }
 }
 return rows;
}
export function buildHair(skin?:T.BufferGeometry){
 const h=new T.Group();h.name='Willow hair';
 // The crown is a real closed-edge shell. Its scalp-facing inner side
 // lies below the outer fringe roots instead of an uncovered strip.
 const pos:number[]=[],uv:number[]=[],idx:number[]=[],n=80,m=28;
 // Explicit nested caps each have a single unique crown point and connected
 // hairline rim. Unlike a normal offset on a tiny-radius pole, the inner
 // cap stays inside the outer and cannot turn back through itself.
 for(let layer=0;layer<2;layer++){
  const start=pos.length/3,offset=layer*.004;
  pos.push(0,1.608+.127-offset,-.006);uv.push(.5,0);
  for(let j=1;j<=m;j++)for(let i=0;i<n;i++){
   const a=-Math.PI*2*i/n,c=Math.cos(a),end=1.58+.40*(1-c)/2-.36*Math.max(c,0),
     p=end*j/m,flute=.0016*Math.cos(7*a+.25*Math.cos(p*2))*Math.sin(p);
   pos.push((.117+flute-offset)*Math.sin(p)*Math.sin(a),1.608+(.127-offset)*Math.cos(p),-.006+(.135+flute-offset)*Math.sin(p)*Math.cos(a));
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
  const cut=1.14+.76*(1-smooth(.46,.86,v)),a=cut+(2*Math.PI-2*cut)*u, side=Math.abs(Math.sin(a)), back=(1-Math.cos(a))/2;
  const support=.016*smooth(.60,.78,v)*(1-smooth(.88,1,v));
  const x=table([[0,.148],[.24,.158],[.52,.140],[.76,.119],[1,.083]],v,1)+support;
  const z=table([[0,.169],[.24,.158],[.52,.124],[.76,.126],[1,.100]],v,1)+support;
  const flutter=.013*Math.sin(v*6+2*a)*Math.sin(Math.PI*v);
  const y=1.152+(.027*Math.cos(4*a+.4)+.019*Math.sin(7*a-.9))*(1-v)*(1-v)+.498*v-.025*Math.sin(Math.PI*v)*side;
  return new T.Vector3((x+flutter)*Math.sin(a),y,-.006+(z+flutter)*Math.cos(a)-(.055+.047*side*side)*(1-smooth(.40,.81,v)));
 },.016,false);
 const gi=new T.BufferGeometry();gi.setAttribute('position',new T.Float32BufferAttribute(inner.position,3));gi.setAttribute('normal',new T.Float32BufferAttribute(inner.normal,3));gi.setAttribute('uv',new T.Float32BufferAttribute(inner.uv,2));gi.setIndex(inner.index);const innerMesh=new T.Mesh(gi,fill(0xefdcba));innerMesh.name='Inner scalp curtain';h.add(innerMesh);
 const ink=new T.MeshBasicMaterial({color:0x7e6c56,side:T.DoubleSide});
 // The original source separates clumps with a few warm ink strands, not a
 // noisy surface texture. A second short tapered stroke rides the actual
 // visible sweep section. It uses the same longitudinal UV for armature
 // binding, so the line sways with the leaf instead of sliding on it.
 for(const k of [...innerLocks,...longLocks,...fringe]){
  const rows=skin?fitHairGuides(k,skin):k.rails,lock=sweptRibbon(k.name,rows,k.normal,fill(k.color),{depth:k.depth,ink,edge:k.edge});h.add(lock);
  if(k.name.startsWith('Inner layered lock')||k.name==='Spring cowlick'||k.name==='Central narrow fringe')continue;
  const d=sweptRibbonData(rows,k.normal,{depth:k.depth}),p:number[]=[],uv:number[]=[],ix:number[]=[];
  const short=/fringe|temple|Front cheek/.test(k.name),from=short?12:14,to=short?49:45;
  const theta=k.edge==='left'?2.17:.97;
  for(let j=from;j<=to;j++){
   const s=d.sections[j],mid=theta+.24*Math.sin((j-from)/(to-from)*Math.PI),r=Math.sin(Math.PI*(j-from)/(to-from));
   const a=Math.max(.002,Math.min(.045,.00085/Math.max(s.halfWidth,s.halfThickness)*r)),epsilon=Math.min(.0010,s.halfThickness*.25);
   const c=new T.Vector3(...s.center),u=new T.Vector3(...s.side),n=new T.Vector3(...s.normal);
   for(const t of [mid-a,mid+a]){const q=c.clone().addScaledVector(u,(s.halfWidth+epsilon)*Math.cos(t)).addScaledVector(n,(s.halfThickness+epsilon)*Math.sin(t));p.push(...q.toArray());uv.push(t/(2*Math.PI),j/56);}
   if(j>from){const a=2*(j-from-1);ix.push(a,a+1,a+2,a+1,a+3,a+2);}
  }
  const g=new T.BufferGeometry();g.setAttribute('position',new T.Float32BufferAttribute(p,3));g.setAttribute('uv',new T.Float32BufferAttribute(uv,2));g.setIndex(ix);g.computeVertexNormals();const line=new T.Mesh(g,ink);line.name=k.name+' strand ink';lock.add(line);
 }
 return h;
}
