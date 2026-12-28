import assert from 'node:assert/strict';
import {Vector3,PlaneGeometry,Float32BufferAttribute,Uint16BufferAttribute} from 'three';
import {anatomicalOpening} from '../../adapters/model/anatomical-opening';
import {subdividePatch,type Patch} from '../../adapters/model/subdivision-patch';
// Invented planar source, normal UV, no Pilot labels, transforms, dimensions or model assets.
const skin=new PlaneGeometry(.12,.08,24,16),p=skin.getAttribute('position'),n=p.count;
skin.setAttribute('skinIndex',new Uint16BufferAttribute(new Uint16Array(4*n),4));
skin.setAttribute('skinWeight',new Float32BufferAttribute(Array.from({length:4*n},(_,k)=>k%4===0?1:0),4));
const layers=[{inset:.12,depth:.0015},{inset:.3,depth:.003},{inset:.44,depth:.0045}];
const test=(rx:number)=>anatomicalOpening(skin,{name:'ExampleSocket',layers,
 level:(g,i)=>Math.hypot((p.getX(i)-.006)/rx,(p.getY(i)-.003)/.012)-1,
 toward:(p,q,z)=>[.006+(p[0]-.006)*(1-q),.003+(p[1]-.003)*(1-q),p[2]-z]});
const shape=test(.017),other=test(.020),map=shape.userData.anatomicalOpenings[0],pos=shape.getAttribute('position');
assert.deepEqual(Array.from(pos.array.slice(0,n*3)),Array.from(p.array));assert.equal(shape.getAttribute('uv').count,pos.count);
assert.equal(map.rings.length,4);assert(map.removedTriangles>10);assert(map.rings[0].length>=10);
for (let j=0;j<4;j++) for(const i of map.rings[j]) {assert(Math.abs(pos.getZ(i)+(layers[j-1]?.depth??0))<1e-7);assert.equal(shape.getAttribute('skinWeight').getX(i),1);}
const counts=new Map<string,number>();const index=shape.index!;
for(let i=0;i<index.count;i+=3)for(let j=0;j<3;j++){const x=index.getX(i+j),y=index.getX(i+(j+1)%3),k=[Math.min(x,y),Math.max(x,y)].join(':');counts.set(k,(counts.get(k)??0)+1);}
for(const ring of map.rings)for(let j=0;j<ring.length;j++){const a=ring[j],b=ring[(j+1)%ring.length];assert.equal(counts.get([Math.min(a,b),Math.max(a,b)].join(':')),2);}
assert.deepEqual(test(.017).userData.anatomicalOpenings,[map]);assert.equal(skin.userData.anatomicalOpenings,undefined);assert.notEqual(other.userData.anatomicalOpenings[0].removedTriangles,map.removedTriangles);
const cube:Patch={vertices:[[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],[-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]],faces:[[3,2,1,0],[4,5,6,7],[0,1,5,4],[1,2,6,5],[2,3,7,6],[3,0,4,7]],labels:{editable:4}};
const CC=subdividePatch(cube,2);assert.equal(CC.faces.length,96);assert.equal(CC.labels.editable,4);assert(CC.faces.every(q=>q.length===4));
console.log('Synthetic mixed-size orbital openings: indexed skin preserved; all wall edges welded; adjustable physical depth; two subdivision levels keep coarse semantic IDs.');

import {ribbonDepthShell} from '../../adapters/model/ribbon-depth-shell';
for(const depth of [new Vector3(0,0,3),new Vector3(1,-2,4)]){
 const axis=depth.clone().normalize(),shell=ribbonDepthShell(depth),point=new Vector3(.7,-.2,.3);
 for(const scale of [.001,1,100]){const [outer,inner]=shell(point,.12*scale,.08*scale);
  assert(Math.abs(outer.clone().sub(inner).dot(axis)-.08*scale)<1e-12);
  assert(outer.clone().sub(inner).cross(axis).length()<1e-12);
  assert(Math.abs(outer.clone().sub(point).dot(axis)-.12*scale)<1e-12);}
 assert.throws(()=>shell(point,0,-1));
}
assert.throws(()=>ribbonDepthShell(new Vector3()));
console.log('Rigid-axis ribbon shell preserves footprint and physical thickness with a rotated frame at three scales.');

// Tabs of two independently warped fan caps. No head units, labels or UVs.
// The first wall starts incorrectly wound: its face normals must actually flip.
import {BufferGeometry} from 'three';
import {bindFinalRingWall} from '../../adapters/model/ring-bridge';
for(const scale of [.001,1,40]){
 const fan=(z:number,back:boolean)=>{const g=new BufferGeometry(),coords=[0,0,z,1,0,z+.1,0,1,z+.3,-1,0,z-.1,0,-1,z+.2].map(t=>t*scale);
  g.setAttribute('position',new Float32BufferAttribute(coords,3));g.setIndex([0,1,2,0,2,3,0,3,4,0,4,1].map((v,i,A)=>back&&i%3?A[i+(i%3===1?1:-1)]:v));return g;};
 const wall=()=>{const g=new BufferGeometry();g.setAttribute('position',new Float32BufferAttribute(new Float32Array(27),3));
   g.setIndex([0,1,4,0,4,3,1,2,5,1,5,4,3,4,7,3,7,6,4,5,8,4,8,7]);return g;};
 const front=fan(2,false),rear=fan(-1,true),w=wall(),ids=[1,2,3];
 bindFinalRingWall(w,front,rear,ids,ids);assert.deepEqual(Array.from(w.index!.array.slice(0,3)),[0,4,1]);
 const wp=w.getAttribute('position'),ap=front.getAttribute('position'),bp=rear.getAttribute('position');
 for(let i=0;i<3;i++)for(let k=0;k<3;k++){const lo=ap.getComponent(i+1,k),hi=bp.getComponent(i+1,k);assert.equal(wp.getComponent(i,k),lo);assert.equal(wp.getComponent(i+6,k),hi);assert(Math.abs(wp.getComponent(i+3,k)-(lo+hi)/2)<1e-6*scale);}
 assert.throws(()=>bindFinalRingWall(wall(),front,front,ids,ids));assert.throws(()=>bindFinalRingWall(wall(),front,rear,[1,2,0],ids));
 assert.throws(()=>bindFinalRingWall(wall(),front,rear,[1,2,2],ids));assert.throws(()=>bindFinalRingWall(wall(),front,rear,[1,2],ids));
}
console.log('Final cap-wall bridges preserve actual seam coordinates, reject internal or twisted paths, and correct winding at all scales.');

import {opticDisk,bevelPosteriorAnnulus} from '../../adapters/model/optic-loops';
for(const side of [-1,1]){
 const fan=(back=false)=>opticDisk(side,4,16,[0,0],f=>[-Math.cos(f*2*Math.PI),.6*Math.sin(f*2*Math.PI)],(x,y)=>(back?-1:1)+.1*y,()=>[0,0],back);
 const f=fan(),r=fan(true),get=(g:BufferGeometry)=>Array.from(g.getAttribute('position').array),oldFront=get(f),oldRear=get(r);
 const s={fraction:.2,radialRange:[.5,1],temporalRange:[.15,.8]};bevelPosteriorAnnulus(f,r,4,16,s);
 assert.deepEqual(get(f),oldFront);const b=r.getAttribute('position'),a=f.getAttribute('position'),temple=1+3*16+8,nose=1+3*16;
 assert(Math.abs((a.getZ(temple)-b.getZ(temple))/(a.getZ(temple)-oldRear[temple*3+2])-.2)<1e-6);
 assert.equal(b.getZ(nose),oldRear[nose*3+2]);assert.equal(b.getZ(0),oldRear[2]);assert.throws(()=>bevelPosteriorAnnulus(f,r,4,15,s));
 assert.throws(()=>bevelPosteriorAnnulus(f,r,4,16,{...s,fraction:0}));
}
console.log('Posterior temporal bevel preserves both optical disks\' front position, neutral nose and centre, and positive thickness.');

import {stationaryTranslation} from '../../adapters/model/stationary-translation';
for(const unit of [.001,1,100]){
 const clamp=(x:number)=>Math.max(0,Math.min(1,x));
 const operation=stationaryTranslation({axis:2,distance:.18*unit,derivativeStep:1e-5*unit,weight:(x,y,z)=>clamp(.5+.45*x/unit+.2*z/unit)});
 for(const x of [-.3,0,.22]){
  const pos=[x*unit,.2*unit,.1*unit] as const,normal=new Vector3(.8,-.2,.4).normalize(),[P,N]=operation.frame(...pos,normal.x,normal.y,normal.z);
  const first=new Vector3(0,1,0).cross(normal).normalize();
  const a=operation.point(pos[0]+first.x*unit*.0001,pos[1]+first.y*unit*.0001,pos[2]+first.z*unit*.0001);
  const tangent=new Vector3(...a).sub(new Vector3(...P)).normalize();
  assert(Math.abs(tangent.dot(new Vector3(...N)))<1e-8);assert.equal(P[0],pos[0]);assert.equal(P[1],pos[1]);
 }
 const anchored=operation.frame(-9*unit,0,0,0,1,0);assert.deepEqual(anchored,[[-9*unit,0,0],[0,1,0]]);
 const fold=stationaryTranslation({axis:0,distance:-2*unit,derivativeStep:1e-5*unit,weight:x=>clamp(.5+x/unit)});
 assert.throws(()=>fold.frame(0,0,0,1,0,0));
}
console.log('Joint skin/accessory rest sculpt checked at three scales, including an untouched attachment and invalid local fold.');

import {mapRestGeometry} from '../../adapters/model/rest-frame-geometry';
for(const rel of [false,true])for(const scale of [.001,1,20]){
 // Coordinates and poses are invented. The offset normal field is the actual
 // inverse transpose for a nonlinear Z displacement in X and Y, not a re-export.
 const g=new PlaneGeometry(1.2*scale,.8*scale,3,2);
 const p=g.getAttribute('position'),n=g.getAttribute('normal'),target=p.clone(),tn=n.clone();
 const dummy=Array.from(g.index!.array),uv=Array.from(g.getAttribute('uv').array);
 const z=(x:number,y:number)=>.13*(x*x+y*y)/scale;
 const map=(x:number,y:number,b:number,nx:number,ny:number,nz:number):[[number,number,number],[number,number,number]]=>{
   const X=nx-.26*x*nz/scale,Y=ny-.26*y*nz/scale,L=Math.hypot(X,Y,nz);
   return [[x,y,b+z(x,y)],[X/L,Y/L,nz/L]];
 };
 for(let i=0;i<p.count;i++){
   target.setXYZ(i,(rel?0:p.getX(i))+.1*scale,rel?0:p.getY(i),rel?0:p.getZ(i));
   tn.setXYZ(i,0,0,rel?0:1);
 }
 const old=p.clone(),norm=n.clone();g.morphTargetsRelative=rel;
 g.morphAttributes.position=[target];g.morphAttributes.normal=[tn];mapRestGeometry(g,map);
 for(let i=0;i<p.count;i++){
   const [want,N]=map(old.getX(i)+.1*scale,old.getY(i),old.getZ(i),norm.getX(i),norm.getY(i),norm.getZ(i));
   for(let k=0;k<3;k++){assert(Math.abs(target.getComponent(i,k)+(rel?p.getComponent(i,k):0)-want[k])<2e-6*scale);
    assert(Math.abs(tn.getComponent(i,k)+(rel?n.getComponent(i,k):0)-N[k])<2e-6);}
 }
 assert.deepEqual(Array.from(g.index!.array),dummy);assert.deepEqual(Array.from(g.getAttribute('uv').array),uv);
}
console.log('Stationary nonlinear geometry maps preserve all absolute and relative morph endpoints/normals, IDs and UVs at three scales.');
import {ribbonChart} from '../../adapters/model/ribbon-chart';
// A corrugated strip and a forked pen (some stations have two disjoint
// intervals). This fixture knows no eye, character, eyelid count or camera.
for(const size of [.001,1,200])for(const source of [
 [[0,0],[2,.12],[3,.8],[4,.4],[4,.7],[3,1.2],[2,.42],[0,.3]],
 [[0,0],[3,0],[3,.4],[1.1,.35],[2.9,.92],[2.9,1.25],[0,.5]]
]){
 const path=source.map(([x,y])=>[x*size,y*size] as [number,number]);
 const {vertices:v,indices:f}=ribbonChart(path,.27*size,.12*size),ends=new Map<string,number>();
 const cross=(x:number[],y:number[],z:number[])=>(y[0]-x[0])*(z[1]-x[1])-(y[1]-x[1])*(z[0]-x[0]);
 let total=0;for(let i=0;i<f.length;i+=3){
  const tri=f.slice(i,i+3),area=cross(v[tri[0]],v[tri[1]],v[tri[2]]);
  assert(area>0);total+=area/2;for(let k=0;k<3;k++){const a=tri[k],b=tri[(k+1)%3],key=[Math.min(a,b),Math.max(a,b)].join(':');ends.set(key,(ends.get(key)??0)+1);}
 }
 const area=Math.abs(path.reduce((a,p,j)=>a+cross([0,0],p,path[(j+1)%path.length])/2,0));
 assert(Math.abs(total-area)<area*1e-9);assert.equal(v.length-ends.size+f.length/3,1);
 assert([...ends.values()].every(i=>i===1||i===2));
 const boundary=new Map<number,number>();for(const [k,n] of ends)if(n===1)for(const id of k.split(':').map(Number))boundary.set(id,1+(boundary.get(id)??0));
 assert([...boundary.values()].every(n=>n===2));assert.equal(new Set(v.map(p=>p.join(':'))).size,v.length);
}
assert.throws(()=>ribbonChart([[0,0],[1,0],[0,1]],1e-20,.1));
console.log('Two painted outlines, three scales: connected welded disks, exact outline areas and positive ribbon cells.');

import {alignBrushToMargin} from '../../adapters/model/brush-margin';
// Rest-space only: axis, signed direction and actual leading-edge IDs are
// supplied by the owner. A translated, mirrored fixture is the same problem.
for(const size of [.001,1,7])for(const sign of [-1,1] as const){
 const band=new PlaneGeometry(2*size,.32*size,4,1),lid=new PlaneGeometry(2*size,.1*size,4,1);
 band.translate(3*size,2*size,0);lid.translate(3*size,1.7*size,0);
 const p=band.getAttribute('position'),idx=Array.from(band.index!.array);
 const old=Array.from(p.array),uv=Array.from(band.getAttribute('uv').array);
 const options={horizontal:0 as const,vertical:1 as const,horizontalSign:sign,rim:[0,1,2,3,4],
  maximumPull:.3*size,underlap:.01*size,upperFollow:.25,fade:[.05,.25,.75,.95] as const,stations:16};
 alignBrushToMargin(band,lid,options);
 assert(Math.abs(p.getY(7)/size-1.74)<1e-5);
 assert(Math.abs(p.getY(2)/size-2.135)<1e-5);
 for(const i of [0,4,5,9])assert.equal(p.getY(i),old[i*3+1]);
 assert.deepEqual(Array.from(band.index!.array),idx);assert.deepEqual(Array.from(band.getAttribute('uv').array),uv);
 assert.throws(()=>alignBrushToMargin(band,lid,{...options,rim:[0,0]}));
 assert.throws(()=>alignBrushToMargin(band,lid,{...options,vertical:0}));
}
console.log('Physical ribbon leading-edge binding respects translated signed rest axes, endpoint anchors, UVs and indices at three scales.');

import './check-supported-travel';

import './check-cage-anchors';
import './check-pilot-malar-binding';

import {rootReliefGain} from '../../adapters/model/shape-forms';
for (const scale of [.001,1,1000]) {
 const gain=(h:number,c:number,t:number)=>rootReliefGain(scale*h,scale*c,-.4,1.65,.16,t,[.32,.62]);
 const thin=gain(2,3,.1),wide=gain(10,3,.1);
 assert(thin>0&&thin<wide&&wide<1);
 assert(thin*3*1.65/(2*(1-.4))<=.16);
 assert(gain(2,3,.45)>thin&&gain(2,3,.45)<1);
 assert.equal(gain(2,3,.62),1);assert.equal(gain(0,3,.1),0);
 assert.equal(gain(10,0,.1),1);assert.equal(gain(0,0,.1),1);
 assert.throws(()=>rootReliefGain(2,3,1,1.65,.16,.1,[.32,.62]));
 assert.throws(()=>rootReliefGain(2,3,.4,1.65,.16,.1,[.6,.3]));
}
console.log('Ribbon root relief bounds physical transverse slope until the free section at three scales.');
