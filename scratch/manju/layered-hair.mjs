import {refineRearReturnShape} from './rear-return-shape.mjs';
import {refineFrontLockShape} from './front-lock-shape.mjs';
import {refineFringeFlow} from './fringe-flow-sculpt.mjs';
import * as T from 'three';
import guides from './layered-hair-guides.json' with {type:'json'};
import {garmentBackSampler,separateContactingTail} from './garment-clearance.mjs';
import {refineFringeForm} from './fringe-form-sculpt.mjs';
import {drawRearSideCurtain} from './side-curtain-sculpt.mjs';
import {sculptFringeGuide,observedPosteriorPoint,constrainedPosteriorRibbon,tuckRoseRoot,separateSplayedLayer,flattenFringeSections} from './fringe-sculpt.mjs';
import {extendClosedRoot} from '../../base/neutral-study/extend-root.mjs';
import {makeContinuousCrownGlint} from './continuous-glint.mjs';
import {refineFringeTaper} from './fringe-taper-sculpt.mjs';
import {refineCrownForm} from './crown-form-sculpt.mjs';
import {sweptRibbonData} from '../../base/neutral-study/swept-ribbon.mjs';
import {topologyReport} from './adapters/neutral-study/semantic-patch.mjs';
import {makeOrbitalBust} from './semantic-face.mjs';
import {makeBust} from './model.mjs';
import {projectedSampler} from '../../base/neutral-study/projected-anchor.mjs';
const sat=x=>Math.max(0,Math.min(1,x));
function ribbonGeometry(data,pigment=null){
 const g=new T.BufferGeometry(),ix=data.indices?data.indices.slice():[],colors=[];
 if(!data.indices)for(const f of data.faces)for(let j=1;j<f.length-1;j++)ix.push(f[0],f[j],f[j+1]);
 g.setAttribute('position',new T.Float32BufferAttribute(data.vertices.flat(),3));g.setIndex(ix);
 // Role records store [longitudinal t, angular u]. Keep actual
 // conventional [u,t] UVs on the portable mesh for future texturing.
 g.setAttribute('uv',new T.Float32BufferAttribute(data.uv.flatMap(([t,u])=>[u,t]),2));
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
 const c0=new T.Color(base),dark=new T.Color(0x332c3a),shine=new T.Color(0x847485),rose=layer==='lining';
 const g=ribbonGeometry(data,([t,u],p)=>{
  if(layer==='scalp')return c0.clone().lerp(dark,.12*(.5+.5*Math.cos(2*Math.PI*u*18)));
  let edge=Math.pow(Math.abs(Math.cos(2*Math.PI*u)),5);
  // Static material pigment along actual anatomical crown height, with
  // separated uneven patch length and jagged boundaries. No camera/light-facing texture.
  const band=.785+.026*Math.sin(2*Math.PI*u*3+index)+.018*Math.sin(u*53+index*.57);
  const width=.037+.011*Math.sin(index*2.3+u*28);
  const patch=.44+.44*Math.sin(u*23+index*1.8);
  const highlight=(accent||layer==='inner')&&Math.sin(2*Math.PI*u)>.05&&patch>.08?Math.pow(sat(1-Math.abs(p[1]-band)/width),.60)*(.05+.08*patch):0;
  if(rose)return c0.clone().lerp(new T.Color(0x8e4c66),.23*edge+.16*(1-t)+.10+(/inner rose curtain ribbon (0|11)$/.test(name)?.24*sat((p[1]-.02)/.40):0));
  return c0.clone().lerp(dark,.43*edge+.08*(.5+.5*Math.sin(t*7+index))).lerp(shine,highlight)
 });
 const mat=new T.MeshBasicMaterial({vertexColors:true,side:T.FrontSide}),m=new T.Mesh(g,mat);m.name=name;m.userData={region:'hair',layer};return m;
}
function outline(m,r=.0025){
 const g=m.geometry.clone(),p=g.attributes.position,n=g.attributes.normal;
 for(let i=0;i<p.count;i++)p.setXYZ(i,p.getX(i)+r*n.getX(i),p.getY(i)+r*n.getY(i),p.getZ(i)+r*n.getZ(i));
 const o=new T.Mesh(g,new T.MeshBasicMaterial({color:0x302934,side:T.BackSide}));o.name=m.name+' / physical outline';o.userData={region:'hair',layer:m.userData.layer,outline:true};return o
}
// Enforce face clearance in fixed anatomical coordinates. Move a whole
// true ribbon cross-section, not a camera-facing mesh or local vertex spike.
// Scalp-root embedding above this facial region remains intentional.
function repairFrontClearance(d,front,margin=.003){
 const N=d.around,R=d.stations+1,V=d.vertices,dirs=[],offsets=[];
 function collision(p,seed=false){const [x,y,z]=p;if(y<.24||y>.68||z<.17||(seed&&Math.abs(x)>.36))return false;const f=front(x,y);return f!==null&&f>.15&&z<f+margin&&z>f-.12}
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
const marks={
 'principal sweep':[.34,.20,.86], 'central thin blade':[.13,.27,.87],
 'slim returning fork':[.34,.28,.80], 'splayed far fringe':[.15,.22,.85],
 'left long lock':[.34,.20,.90], 'right long lock':[.16,.20,.90],
 'rear mantle lock 2':[.34,.23,.91], 'rear mantle lock 3':[.15,.24,.90],
 'rear mantle lock 4':[.34,.25,.92], 'rear mantle lock 5':[.15,.23,.91],
 'rear mantle lock 6':[.35,.21,.92], 'rear mantle lock 7':[.16,.24,.90],
 'rear crossing lock left':[.34,.12,.94],'rear crossing lock right':[.16,.13,.94],
 'rose middle tapered left':[.34,.34,.91], 'rose inner hooked right':[.16,.30,.90],
 'rose outer curved right':[.34,.25,.91],'rose outer hooked left':[.16,.27,.90],
 'rose middle inner left':[.34,.3,.94]
};
function physicalStroke(q,d){
 const guide=marks[q.name];if(!guide)return null;
 const [u,lo,hi]=guide,N=d.around,R=d.stations,V=d.vertices,ps=[],ix=[];
 const point=(j,f)=>{
  const a=((f%1+1)%1)*N,k=Math.floor(a),e=a-k,p=new T.Vector3(...V[j*N+k]).lerp(new T.Vector3(...V[j*N+(k+1)%N]),e);
  const c=V.slice(j*N,(j+1)*N).reduce((z,z1)=>z.add(new T.Vector3(...z1)),new T.Vector3()).multiplyScalar(1/N);
  return p.addScaledVector(p.clone().sub(c).normalize(),.0020)
 };
 // Original authored t UV remains unchanged even when extra root rings
 // are attached. Anchor the decorative ink to this persisted surface
 // coordinate, not the new total ring count.
 for(let j=0;j<=R;j++){
  const originalT=d.uv[j*N][0];if(originalT<lo||originalT>hi)continue;
  const t=(originalT-lo)/(hi-lo),r=.011*Math.pow(Math.sin(Math.PI*sat(t)),.7)+.00015,angle=u+.008*Math.sin(5*t);
  ps.push(...point(j,angle-r).toArray(),...point(j,angle+r).toArray());
  const a=ps.length/3-2;if(a>0)ix.push(a-2,a-1,a,a-1,a+1,a);
 }
 const g=new T.BufferGeometry();g.setAttribute('position',new T.Float32BufferAttribute(ps,3));g.setIndex(ix);g.computeVertexNormals();
 const m=new T.Mesh(g,new T.MeshBasicMaterial({color:q.layer==='lining'?0xa05a69:0x39313b,side:T.DoubleSide}));
 m.name=q.name+' / surface-anchored ink';m.userData={region:'hair',layer:q.layer,decoration:true};return m;
}
// Sharp pigment patches are clipped directly against the real triangulated
// outer surface. Each new point is barycentrically on its actual triangle
// plus a tiny normal offset. This approximates anime ink and painted shine
// without generated textures, billboards, or camera-dependent geometry.
function crownGlints(q,d,ordinal){
 if(q.layer==='lining'||q.layer==='scalp'||(!q.accent&&q.layer!=='inner'))return null;
 const P=d.vertices,I=d.indices,uv=d.uv,positions=[];
 if(!I)return null;
 function meet(a,b,u){return a.map((v,k)=>v+(b[k]-v)*u)}
 function clip(poly,field){const result=[];for(let j=0;j<poly.length;j++){const A=poly[j],B=poly[(j+1)%poly.length],a=field(A),b=field(B);
  if(a>=0)result.push(A);if((a>=0)!=(b>=0))result.push(meet(A,B,a/(a-b)));
 }return result}
 for(let k=0;k<I.length;k+=3){
  const ids=I.slice(k,k+3);if(ids.some(i=>uv[i][1]<.025||uv[i][1]>.475))continue;
  const v=ids.map(i=>[...P[i],uv[i][1]]);
  const band=a=>a[1]-(.785+.026*Math.sin(2*Math.PI*a[3]*4+ordinal)+.011*Math.sin(a[3]*63+ordinal*.7));
  const width=a=>.014+.009*Math.sin(a[3]*32+ordinal*1.6);
  const mask=a=>Math.sin(a[3]*21+ordinal*1.7)-(-.05+.30*Math.sin(ordinal*.73));
  let poly=clip(clip(clip(v,a=>band(a)+width(a)),a=>width(a)-band(a)),mask);if(poly.length<3)continue;
  const normal=new T.Vector3(...v[1].slice(0,3)).sub(new T.Vector3(...v[0].slice(0,3))).cross(new T.Vector3(...v[2].slice(0,3)).sub(new T.Vector3(...v[0].slice(0,3)))).normalize().multiplyScalar(.0018);
  const point=a=>new T.Vector3(...a.slice(0,3)).add(normal).toArray();
  for(let j=1;j<poly.length-1;j++)positions.push(...point(poly[0]),...point(poly[j]),...point(poly[j+1]));
 }
 if(positions.length===0)return null;
 const g=new T.BufferGeometry();g.setAttribute('position',new T.Float32BufferAttribute(positions,3));g.computeVertexNormals();
 const mat=new T.MeshBasicMaterial({color:q.layer==='inner'?0x746578:ordinal%3===0?0x7b6c7e:0x736579,side:T.FrontSide}),m=new T.Mesh(g,mat);
 m.name=q.name+' / surface pigment glint';m.userData={region:'hair',layer:q.layer,decoration:true};return m;
}
export function makeLayeredHair({headGeometry=null,repair=true,ribbonFactory=sharedRibbon,extendRoots=true,fringeStudy=null,garmentRoot=null,poseHeads=null,sideHeadGeometry=null,fringeFlow=null,crownForm=null,fringeTaper=null,glintStudy=null,frontLockShape=null,rearReturnShape=null}={}){
 if(rearReturnShape!==null&&(rearReturnShape!=='short-return'||frontLockShape!=='collar-clear'))throw Error('Rear return edit requires frozen R84b role geometry');
 if(frontLockShape!==null&&(frontLockShape!=='collar-clear'||fringeStudy!=='observed67'||fringeFlow!=='groom-safe'||crownForm!=='observed75'||fringeTaper!=='shifted'||glintStudy!=='satin'))throw Error('Front lock edit requires frozen R77 geometry');
 if(glintStudy&&fringeTaper!=='shifted')throw Error('Continuous pigment validation requires the frozen R76 geometry');
 if(fringeTaper&&crownForm!=='observed75')throw Error('Fringe taper needs the fixed crown baseline');
 if(crownForm&&fringeFlow!=='groom-safe')throw Error('Observed crown requires the frozen groom-safe geometry');
 if(fringeFlow&&fringeStudy!=='observed67')throw Error('Fringe flow refinement requires the frozen observed67 hair');
 if(repair&&!headGeometry)headGeometry=makeOrbitalBust({withMouth:true,withEars:true,earOffset:[.038,-.020],earFork:1,earRetopo:true,clothes:false}).root.children.find(o=>o.name==='head').geometry;
 const front=repair?projectedSampler(headGeometry):null;let poseFront=null;
 if(['observed47','observed48','observed51','observed52','observed53','observed54','observed55','observed56','observed57','observed65' ,'observed67'].includes(fringeStudy)&&repair){
  const heads=poseHeads??[{eyeOpen:.28},{eyeOpen:.10},{mouthOpen:1.4},{mouthOpen:2}].map(c=>makeOrbitalBust({withMouth:true,withEars:true,earOffset:[.038,-.020],earFork:1,earRetopo:true,clothes:false,faceSculpt:'balanced',eyeSculpt:true,...c}).root.children.find(o=>o.name==='head').geometry);
  if(heads.length!==4)throw Error('Observed model requires four actual expression head meshes');
  const samples=[front,...heads.map(g=>projectedSampler(g))];
  poseFront=(x,y)=>{const z=samples.map(fn=>fn(x,y)).filter(v=>v!==null);return z.length?Math.max(...z):null};
 }
 const headBack=['observed43','observed44','observed45','observed47','observed48','observed51','observed52','observed53','observed54','observed55','observed56','observed57','observed65' ,'observed67'].includes(fringeStudy)&&headGeometry?projectedSampler(headGeometry,[0,1,2],-1):null;
 const back=['observed44','observed45','observed47','observed48','observed51','observed52','observed53','observed54','observed55','observed56','observed57','observed65' ,'observed67'].includes(fringeStudy)?garmentBackSampler(garmentRoot,headBack):headBack;
 const cloth=['observed45','observed47','observed48','observed51','observed52','observed53','observed54','observed55','observed56','observed57','observed65' ,'observed67'].includes(fringeStudy)?garmentBackSampler(garmentRoot,null):null;
 const root=new T.Group();root.name='Manju explicit layered hair';const groups={};for(const k of ['scalp','inner','lining','outer']){groups[k]=new T.Group();groups[k].name=k;root.add(groups[k])}
 const stats=[],records=[];const sc=scalpData();if(['observed43','observed44','observed45','observed47','observed48','observed51','observed52','observed53','observed54','observed55','observed56','observed57','observed65' ,'observed67'].includes(fringeStudy)){
  sc.vertices=sc.vertices.map(p=>observedPosteriorPoint(p,fringeStudy,back));let v=0;
  for(const f of sc.faces){const a=new T.Vector3(...sc.vertices[f[0]]);for(let j=1;j<f.length-1;j++)v+=a.dot(new T.Vector3(...sc.vertices[f[j]]).cross(new T.Vector3(...sc.vertices[f[j+1]])))}
  sc.volume=v/6;if(!(sc.volume>0))throw Error('Observed scalp volume not positive');
 }const sr=topologyReport(sc);
 if(sr.nonManifold||sr.misoriented||sr.components!==1||sr.boundaryLoops.length)throw Error('Scalp volume not closed');
 const cap=mesh(sc,'closed scalp root cap','scalp',0x4a4250);groups.scalp.add(cap);records.push({name:cap.name,data:sc,mesh:cap,layer:'scalp'});
 stats.push({name:cap.name,layer:'scalp',vertices:sc.vertices.length,faces:sc.faces.length,volume:sc.volume,boundary:0});
 for(const [j,original] of guides.ribbons.entries()){
  const r=sculptFringeGuide(original,fringeStudy);
  const s=r.layer==='outer'?36:r.layer==='inner'?26:28;let d=ribbonFactory(r.rows,r.normal,{stations:s,around:12,depth:r.depth});const sampledFront=(poseFront&&r.name==='right long lock')?poseFront:front;const margin=(poseFront&&r.name==='right long lock')?.012:.003;const clearance=sampledFront?repairFrontClearance(d,sampledFront,margin):{rings:0,maximumH:0};if(sampledFront){const c=repairFrontClearance(d,sampledFront,margin);clearance.secondPass=c}if(extendRoots&&r.rootExtension)d=extendClosedRoot(d,r.rootExtension.centers,r.rootExtension.scales);
  if(['observed43','observed44','observed45','observed47','observed48','observed51','observed52','observed53','observed54','observed55','observed56','observed57','observed65' ,'observed67'].includes(fringeStudy)&&!(['observed44','observed45','observed47','observed48','observed51','observed52','observed53','observed54','observed55','observed56','observed57','observed65' ,'observed67'].includes(fringeStudy)&&r.name==='rose central fine return'))d.vertices=constrainedPosteriorRibbon(d,back);
   if(['observed45','observed47','observed48','observed51','observed52','observed53','observed54','observed55','observed56','observed57','observed65' ,'observed67'].includes(fringeStudy)&&/^(inner rose curtain ribbon (0|10|11)|rear mantle lock (0|1|8|9)|rose lining clump (10|11)|rose middle tapered left|rose outer curved right|rose outer hooked left|shoulder flip (-1|1):0)$/.test(r.name)){
   const q=separateContactingTail(d,cloth);d.vertices=q.vertices;clearance.garment={maximumH:q.maximumH,sections:q.sections};
  }
  if(['observed55','observed56','observed57','observed65' ,'observed67'].includes(fringeStudy)&&r.name==='splayed far fringe')d.vertices=d.vertices.map(separateSplayedLayer);
  if(['observed56','observed57','observed65' ,'observed67'].includes(fringeStudy)&&['principal sweep','central thin blade'].includes(r.name))d.vertices=flattenFringeSections(d,fringeStudy!=='observed56');
  if(['observed65' ,'observed67'].includes(fringeStudy)&&/^rear mantle lock (0|9)$/.test(r.name)){const sign=r.name.endsWith('0')?1:-1,skin=projectedSampler(sideHeadGeometry??garmentRoot?.children.find(o=>o.name==='head'||o.userData.semanticName==='head')?.geometry??headGeometry,[2,1,0],sign);d.vertices=drawRearSideCurtain(d,sign,skin);}
  if(fringeStudy==='observed67'&&['slim returning fork','splayed far fringe','last right narrow wisp'].includes(r.name))d.vertices=refineFringeForm(d,r.name);
  if(fringeFlow)d.vertices=refineFringeFlow(d,r.name,fringeFlow);
  if(['observed48','observed51','observed52','observed53','observed54','observed55','observed56','observed57','observed65' ,'observed67'].includes(fringeStudy)&&r.name==='rose central fine return')d.vertices=d.vertices.map(tuckRoseRoot);
  if(crownForm)d.vertices=refineCrownForm(d,r.name,crownForm);
  if(fringeTaper)d.vertices=refineFringeTaper(d,r.name,fringeTaper);
  if(frontLockShape)d.vertices=refineFrontLockShape(d,r.name);
  if(rearReturnShape)d.vertices=refineRearReturnShape(d,r.name);
  let signed=0;const ix=d.indices||d.faces.flatMap(f=>f.slice(1,-1).flatMap((_,k)=>[f[0],f[k+1],f[k+2]]));for(let k=0;k<ix.length;k+=3)signed+=new T.Vector3(...d.vertices[ix[k]]).dot(new T.Vector3(...d.vertices[ix[k+1]]).cross(new T.Vector3(...d.vertices[ix[k+2]])))
   d.volume=signed/6;if(d.volume<=0)throw Error('Physical strand signed volume not positive '+r.name);const rep=topologyReport(d);
  if(rep.components!==1||rep.misoriented||rep.nonManifold||rep.boundaryLoops.length||d.volume<=1e-10)throw Error('Unclosed ribbon '+r.name);
  const o=mesh(d,r.name,r.layer,r.color,j,r.accent);groups[r.layer].add(o);
  if(r.accent)groups[r.layer].add(outline(o));const stroke=physicalStroke(r,d);if(stroke)groups[r.layer].add(stroke);const glint=glintStudy?makeContinuousCrownGlint(r,o,j,glintStudy):crownGlints(r,d,j);if(glint)groups[r.layer].add(glint);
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
