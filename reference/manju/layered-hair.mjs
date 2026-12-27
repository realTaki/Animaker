import * as T from 'three';
import guides from './layered-hair-guides.json' with {type:'json'};
import {sweptRibbonData} from '../../base/neutral-study/swept-ribbon.mjs';
import {topologyReport} from '../../base/neutral-study/semantic-patch.mjs';
import {makeOrbitalBust} from './semantic-face.mjs';
import {makeBust} from './model.mjs';
import {projectedSampler} from '../../base/neutral-study/projected-anchor.mjs';
const sat=x=>Math.max(0,Math.min(1,x));
function ribbonGeometry(data,pigment=null){
 const g=new T.BufferGeometry(),ix=data.indices?data.indices.slice():[],colors=[];
 if(!data.indices)for(const f of data.faces)for(let j=1;j<f.length-1;j++)ix.push(f[0],f[j],f[j+1]);
 g.setAttribute('position',new T.Float32BufferAttribute(data.vertices.flat(),3));g.setIndex(ix);
 if(pigment)for(const [i,p] of data.vertices.entries()){const c=pigment(data.uv[i],p,i);colors.push(c.r,c.g,c.b)}
 if(pigment)g.setAttribute('color',new T.Float32BufferAttribute(colors,3));g.computeVertexNormals();g.computeBoundingSphere();return g;
}
function sharedRibbon(rows,normal,{stations,around,depth}){
 const d=sweptRibbonData(rows,normal,{samples:stations,around,depth}),V=d.vertices,I=d.indices;
 let v=0;for(let k=0;k<I.length;k+=3)v+=new T.Vector3(...V[I[k]]).dot(new T.Vector3(...V[I[k+1]]).cross(new T.Vector3(...V[I[k+2]])));
 if(v<0){for(let k=0;k<I.length;k+=3)[I[k+1],I[k+2]]=[I[k+2],I[k+1]];for(const f of d.faces)f.reverse()}
 return {...d,uv:Array.from({length:d.uv.length/2},(_,i)=>[d.uv[i*2+1],d.uv[i*2]]),stations,around,volume:Math.abs(v)/6}
}

// A short, actually closed skin-fitting crown cap; the long old mantle
// is deliberately absent. The cap is only a root/occlusion underlayer.
export function scalpData(){
 const rows=guides.scalp.rings,N=rows[0].length,R=rows.length,P=rows.flat().map(v=>v.slice()),F=[],N0=P.length;
 const inside=P.map(p=>{const v=new T.Vector3(...p).sub(new T.Vector3(0,.52,0)).normalize().multiplyScalar(.012);return [p[0]-v.x,p[1]-v.y,p[2]-v.z]});
 P.push(...inside);
 for(let j=0;j<R-1;j++)for(let i=0;i<N;i++){
  const a=j*N+i,b=j*N+(i+1)%N,f=[a,b,b+N,a+N];F.push(f,f.map(x=>x+N0).reverse());
 }
 for(let i=0;i<N;i++){let j=(i+1)%N;F.push([j,i,i+N0,j+N0])}
 const a=P.length,b=a+1,top=rows.at(-1).reduce((q,v)=>q.map((x,i)=>x+v[i]/N),[0,0,0]);P.push(top,[top[0],top[1]-.012,top[2]]);
 for(let i=0;i<N;i++){const k=(R-1)*N+i,j=(R-1)*N+(i+1)%N;F.push([k,j,a],[j+N0,k+N0,b])}
 let volume=0;for(const f of F){const A=new T.Vector3(...P[f[0]]);for(let j=1;j<f.length-1;j++)volume+=A.dot(new T.Vector3(...P[f[j]]).cross(new T.Vector3(...P[f[j+1]])))}
 if(volume<0)for(const f of F)f.reverse();
 return {vertices:P,faces:F,uv:P.map((p,i)=>[sat((p[1]-.3)/.76),(Math.atan2(p[0],p[2])/(2*Math.PI)+1)%1]),volume:Math.abs(volume)/6};
}
function mesh(data,name,layer,base,index=0,accent=false){
 const c0=new T.Color(base),dark=new T.Color(0x332c3a),shine=new T.Color(0x6b6173),rose=layer==='lining';
 const g=ribbonGeometry(data,([t,u],p)=>{
  if(layer==='scalp')return c0.clone().lerp(dark,.12*(.5+.5*Math.cos(2*Math.PI*u*18)));
  let edge=Math.pow(Math.abs(Math.cos(2*Math.PI*u)),5),band=/rear |shoulder flip/.test(name)?.17:.34,highlight=accent&&Math.sin(2*Math.PI*u)>0?Math.exp(-((t-(band+.035*Math.sin(2*Math.PI*u*3+index)+.008*Math.sin(u*53)))**2)/.0038)*.42:0;
  if(rose)return c0.clone().lerp(new T.Color(0x8e4c66),.11*edge+.16*(1-t));
  return c0.clone().lerp(dark,.28*edge+.07*(.5+.5*Math.sin(t*7+index))).lerp(shine,highlight)
 });
 const mat=new T.MeshBasicMaterial({vertexColors:true,side:T.FrontSide}),m=new T.Mesh(g,mat);m.name=name;m.userData={region:'hair',layer};return m;
}
function outline(m,r=.0016){
 const g=m.geometry.clone(),p=g.attributes.position,n=g.attributes.normal;
 for(let i=0;i<p.count;i++)p.setXYZ(i,p.getX(i)+r*n.getX(i),p.getY(i)+r*n.getY(i),p.getZ(i)+r*n.getZ(i));
 const o=new T.Mesh(g,new T.MeshBasicMaterial({color:0x342e3b,side:T.BackSide}));o.name=m.name+' / physical outline';o.userData={region:'hair',layer:m.userData.layer,outline:true};return o
}
// Enforce face clearance in fixed anatomical coordinates. Move a whole
// true ribbon cross-section, not a camera-facing mesh or local vertex spike.
// Scalp-root embedding above this facial region remains intentional.
function repairFrontClearance(d,front){
 const N=d.around,R=d.stations+1,V=d.vertices,dirs=[],offsets=[];
 function collision(p,seed=false){const [x,y,z]=p;if(y<.24||y>.68||z<.17||(seed&&Math.abs(x)>.36))return false;const f=front(x,y);return f!==null&&f>.15&&z<f+.003&&z>f-.12}
 for(let j=0;j<R;j++){
  const points=V.slice(j*N,(j+1)*N),c=points.reduce((a,p)=>a.map((x,k)=>x+p[k]/N),[0,0,0]),dir=new T.Vector3(c[0],0,Math.max(.07,c[2])).normalize();dirs.push(dir.toArray());
  const bad=points.some(p=>collision(p,true));if(!bad){offsets.push(0);continue}
  const test=s=>points.some(p=>collision([p[0]+s*dir.x,p[1],p[2]+s*dir.z]));
  let lo=0,hi=.13;if(test(hi)){offsets.push(hi);continue}for(let k=0;k<12;k++){const mid=(lo+hi)/2;if(test(mid))lo=mid;else hi=mid}offsets.push(hi)
 }
 const smooth=offsets.map((s,j)=>Math.max(s,.66*(offsets[j-1]||0),.66*(offsets[j+1]||0),.26*(offsets[j-2]||0),.26*(offsets[j+2]||0)));
 for(let j=0;j<R;j++)for(let i=0;i<N;i++){const p=V[j*N+i];p[0]+=dirs[j][0]*smooth[j];p[2]+=dirs[j][2]*smooth[j]}
 for(const [k,j] of [[V.length-2,0],[V.length-1,R-1]]){V[k][0]+=dirs[j][0]*smooth[j];V[k][2]+=dirs[j][2]*smooth[j]}
 return {rings:smooth.filter(q=>q>0).length,maximumH:Math.max(...smooth)}
}
export function makeLayeredHair({headGeometry=null,repair=true,ribbonFactory=sharedRibbon}={}){
 if(repair&&!headGeometry)headGeometry=makeOrbitalBust({withMouth:true,withEars:true,earOffset:[.038,-.020],earFork:1,earRetopo:true,clothes:false}).root.children.find(o=>o.name==='head').geometry;
 const front=repair?projectedSampler(headGeometry):null;
 const root=new T.Group();root.name='Manju explicit layered hair';const groups={};for(const k of ['scalp','inner','lining','outer']){groups[k]=new T.Group();groups[k].name=k;root.add(groups[k])}
 const stats=[],records=[];const sc=scalpData(),sr=topologyReport(sc);
 if(sr.nonManifold||sr.misoriented||sr.components!==1||sr.boundaryLoops.length)throw Error('Scalp volume not closed');
 const cap=mesh(sc,'closed scalp root cap','scalp',0x4a4250);groups.scalp.add(cap);records.push({name:cap.name,data:sc,mesh:cap,layer:'scalp'});
 stats.push({name:cap.name,layer:'scalp',vertices:sc.vertices.length,faces:sc.faces.length,volume:sc.volume,boundary:0});
 for(const [j,r] of guides.ribbons.entries()){
  const s=r.layer==='outer'?36:r.layer==='inner'?26:28,d=ribbonFactory(r.rows,r.normal,{stations:s,around:12,depth:r.depth});const clearance=front?repairFrontClearance(d,front):{rings:0,maximumH:0};if(front){const c=repairFrontClearance(d,front);clearance.secondPass=c}
   let signed=0;const ix=d.indices||d.faces.flatMap(f=>f.slice(1,-1).flatMap((_,k)=>[f[0],f[k+1],f[k+2]]));for(let k=0;k<ix.length;k+=3)signed+=new T.Vector3(...d.vertices[ix[k]]).dot(new T.Vector3(...d.vertices[ix[k+1]]).cross(new T.Vector3(...d.vertices[ix[k+2]])))
   d.volume=signed/6;if(d.volume<=0)throw Error('Physical strand signed volume not positive '+r.name);const rep=topologyReport(d);
  if(rep.components!==1||rep.misoriented||rep.nonManifold||rep.boundaryLoops.length||d.volume<=1e-10)throw Error('Unclosed ribbon '+r.name);
  const o=mesh(d,r.name,r.layer,r.color,j,r.accent);groups[r.layer].add(o);
  if(r.accent)groups[r.layer].add(outline(o));
  records.push({name:r.name,data:d,mesh:o,layer:r.layer});
  stats.push({name:r.name,layer:r.layer,vertices:d.vertices.length,faces:d.faces.length,volume:d.volume,boundary:0,clearance})
 }
 return {root,groups,records,stats}
}
export function makeHairStudy(){
 const a=makeOrbitalBust({withMouth:true,withEars:true,earOffset:[.038,-.020],earFork:1,earRetopo:true}).root;
 const b=makeOrbitalBust({withMouth:true,withEars:true,earOffset:[.038,-.020],earFork:1,earRetopo:true}).root;
 const old=makeBust({shape:'sculpt',hair:true,clothes:false,connected:true}),oldHair=new T.Group();oldHair.name='previous continuous mantle';
 for(const o of [...old.children])if(o.isGroup||/root-to-tip crown and mantle|inside rose curtain|fixed crown ink groove|crown sheen|crown ahoge/.test(o.name))oldHair.add(o);
 a.add(oldHair);const L=makeLayeredHair({headGeometry:b.children.find(o=>o.name==='head').geometry});b.add(L.root);return {old:a,new:b,oldHair,...L}
}
