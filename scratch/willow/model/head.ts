import * as T from 'three';
import {subdivideMesh} from '../../../base/neutral-study/subdivide-quad.mjs';
import {geometryFromVertices} from '../../../base/neutral-study/indexed-surface.mjs';
import {projectedSampler} from '../../../base/neutral-study/projected-anchor.mjs';
import {surfaceStroke} from '../../../base/model/surface-stroke';
import {carve} from '../../../base/model/form';
import {earField,type EarForm} from '../../../base/model/auricle';
import vertices from '../profile/head-cage-vertices.json';
import topology from '../profile/head-cage-topology.json';
import seatVertices from '../profile/head-seat-vertices.json';
import seatTopology from '../profile/head-seat-topology.json';
import {willow} from '../profile/wardrobe';

const TAU=Math.PI*2;
const material=(color:number)=>new T.MeshStandardMaterial({color,roughness:1,side:T.DoubleSide});
/** A fixed explicit ring cage. Editing vertex positions is separate from
 * topology. Subdivision preserves the editable original; no camera input. */
export function neutralHead(level=2,eyeOpenings=true){
 let mesh={vertices:(eyeOpenings?vertices:seatVertices).map(v=>v.slice()),faces:(eyeOpenings?topology.faces:seatTopology.faces).map(f=>f.slice())};
 for(let i=0;i<level;i++)mesh=subdivideMesh(mesh);
 const indices:number[]=[];
 for(const f of mesh.faces)for(let j=1;j+1<f.length;j++)indices.push(f[0],f[j],f[j+1]);
 const positions=mesh.vertices.flat();
 // UV map is stable across position edits: a unique constant slot per vertex
 // for now. Painted features use physical surface anchors, not a face bitmap.
 const uv=Array.from({length:mesh.vertices.length},(_,i)=>[i%64/63,Math.floor(i/64)/Math.max(1,Math.ceil(mesh.vertices.length/64)-1)]).flat();
 const g=geometryFromVertices({vertexCount:mesh.vertices.length,indices,uv},positions);
 return g;
}
export const WILLOW_HEAD={
 skin:0xffe3d0,white:0xfff8ec,lash:0x47342d,irisEdge:0x4c7496,irisBlue:0x8fc1d9,pupil:0x2f3d5b,hair:0xf1dfb7
};
const mesh=(name:string,g:T.BufferGeometry,color:number,basic=false)=>{
 const m=new T.Mesh(g,basic?new T.MeshBasicMaterial({color,side:T.DoubleSide}):material(color));m.name=name;return m;
};
function patch(name:string,nu:number,nv:number,fn:(u:number,v:number)=>T.Vector3,color:number,basic=true){
 const a:number[]=[],idx:number[]=[];
 for(let j=0;j<=nv;j++)for(let i=0;i<=nu;i++){a.push(...fn(i/nu,j/nv).toArray());if(i&&j){const k=j*(nu+1)+i;idx.push(k-1,k-nu-2,k-nu-1,k-1,k-nu-1,k);}}
 const g=new T.BufferGeometry();g.setAttribute('position',new T.Float32BufferAttribute(a,3));g.setIndex(idx);g.computeVertexNormals();return mesh(name,g,color,basic);
}
export async function buildHeadStudy(level=2,optics=true){
 const root=new T.Group();root.name='Willow neutral head';const P=WILLOW_HEAD,g=neutralHead(level),skin=mesh('Explicit low polygon head',g,P.skin);root.add(skin);
 const closedSample=projectedSampler(neutralHead(level,false));
 const sample=projectedSampler(g),depth=(x:number,y:number)=>sample(x,y)??closedSample(x,y)??.07;
 const seat=(x:number,y:number)=>closedSample(x,y)??.07;
 const ear: EarForm={center:[.100,1.545,.001],width:.0215,height:.026,depth:.0055,lean:.12,flare:.10,tilt:.12,lobeTaper:.22,lobeRake:.004,tragus:.003,helix:.0034,innerCup:.0045};
 for(const s of [1,-1]){
  const form=await carve((x,y,z)=>earField(ear,Math.abs(x),y,z),new T.Vector3(s>0?.077:-.122,1.506,-.032),new T.Vector3(s>0?.122:-.077,1.580,.039),.0028);
  const eg=new T.BufferGeometry();eg.setAttribute('position',new T.Float32BufferAttribute(form.position,3));eg.setAttribute('normal',new T.Float32BufferAttribute(form.normal,3));eg.setIndex(form.index);root.add(mesh('Auricle '+s,eg,P.skin));
  // The helix and inner bowl are on the actual side surface, not a
  // front-facing painted ear disk. The same anatomically fixed side sample
  // works when shown at a completely different camera yaw.
  const earSample=projectedSampler(eg,[2,1,0],s);
  for(const [name,controls] of [
    ['Inner ear helix',[[.009,1.536,.00035],[-.001,1.567,.0009],[-.013,1.558,.00085],[-.009,1.540,.00045]]],
    ['Inner ear cup',[[.010,1.542,.00035],[-.002,1.553,.00075],[-.009,1.544,.0008],[.004,1.534,.00035]]]
  ] as [string,number[][]][]){
    const ink=surfaceStroke(name+' '+s,controls,(z,y)=>s*(earSample(z,y)??s*.095),0xb98a7b,.0006,28);
    const p=ink.geometry.getAttribute('position');for(let i=0;i<p.count;i++){const z=p.getX(i),y=p.getY(i),x=s*p.getZ(i);p.setXYZ(i,x,y,z)}ink.geometry.computeVertexNormals();root.add(ink);
  }

 }
 if(!optics)return root;
 // A surface-following, fixed optical iris/eyelid set; every mark is
 // anchored on the actual posed neutral head. No sprite or yaw correction.
 const ey=1.5658,cx=.0467,ex=.0263;
 const uvEye=(s:number,u:number,v:number,extra=0)=>{
  const t=2*u-1,x=s*(cx+ex*t),arch=Math.pow(Math.max(0,1-t*t),.75),mid=ey+.003*t;
  const y=mid+(-.0155+.037*v)*arch,z=seat(x,y)-.0045+.0020*arch*Math.sin(Math.PI*v)+extra;
  return new T.Vector3(x,y,z);
 };
 const zEye=(s:number,x:number,y:number)=>{
  const t=Math.max(-1,Math.min(1,(s*x-cx)/ex)),arch=Math.pow(Math.max(0,1-t*t),.75),mid=ey+.003*t;
  const v=Math.max(0,Math.min(1,(y-mid+.0155*arch)/Math.max(.0001,.037*arch)));
  return seat(x,y)-.0044+.0020*arch*Math.sin(Math.PI*v);
 };
 function disc(name:string,s:number,x0:number,y0:number,rx:number,ry:number,col:number,lift:number){
  return patch(name,48,7,(u,v)=>{const a=u*TAU,x=s*(x0+rx*v*Math.cos(a)),y=y0+ry*v*Math.sin(a);return new T.Vector3(x,y,zEye(s,x,y)+lift);},col);
 }
 for(const s of [1,-1]){
   root.add(patch('White of eye '+s,36,10,(u,v)=>uvEye(s,u,v),P.white));
   root.add(disc('Iris dark limbus '+s,s,cx,ey+.001,.0131,.0163,P.irisEdge,.0007));
   root.add(disc('Iris blue '+s,s,cx,ey+.0002,.0118,.0148,P.irisBlue,.0011));
   root.add(patch('Iris upper ink wash '+s,28,6,(u,v)=>{const th=Math.PI*u,x=s*(cx+.0116*v*Math.cos(th)),y=ey+.0006+.0144*v*Math.sin(th);return new T.Vector3(x,y,zEye(s,x,y)+.0013)},0x688aaf));
   root.add(disc('Pupil '+s,s,cx,ey+.004,.00175,.0055,P.pupil,.0016));
   root.add(disc('Lower iris blush '+s,s,cx,ey-.009,.0052,.0030,0xc3b8cc,.0015));
   root.add(disc('Upper specular light '+s,s,cx-.0043,ey+.009,.0020,.0026,0xf8f9fe,.00195));
   root.add(disc('Lower eye light '+s,s,cx+.0044,ey-.010,.0016,.0017,0xfff9ee,.0019));
   const sx=(x:number)=>s*x;
   // The actual subdivided open boundary is the eyelid anchor. Draw a
   // narrow tapered 3D ribbon over its upper rim instead of painting a
   // floating eye-shaped polygon onto the cheek.
   const indices=g.index!.array,positions=g.getAttribute('position');
   const hits=new Map<string,{a:number,b:number,n:number}>();
   for(let j=0;j<indices.length;j+=3){const t=[indices[j],indices[j+1],indices[j+2]];for(let k=0;k<3;k++){const a=t[k],b=t[(k+1)%3],key=[Math.min(a,b),Math.max(a,b)].join(',');const old=hits.get(key);if(old)old.n++;else hits.set(key,{a,b,n:1})}}
   const rimIDs=new Set<number>();
   for(const {a,b,n} of hits.values())if(n===1&&positions.getY(a)>1.540&&positions.getY(b)>1.540&&s*positions.getX(a)>0&&s*positions.getX(b)>0){rimIDs.add(a);rimIDs.add(b);}
   const rim=Array.from(rimIDs).map(i=>new T.Vector3().fromBufferAttribute(positions,i)).sort((a,b)=>Math.atan2((a.y-ey)/.017,(s*a.x-cx)/.0238)-Math.atan2((b.y-ey)/.017,(s*b.x-cx)/.0238));
   if(rim.length<24)throw Error('Missing real eyelid boundary');
   const lashPositions:number[]=[],lashIndex:number[]=[];
   for(let i=0;i<rim.length;i++){
      const p=rim[i],d=new T.Vector2(s*p.x-cx,p.y-ey).normalize(),upper=Math.max(0,d.y),outer=Math.max(0,d.x);
      const wide=.00023+.0052*Math.pow(upper,.52)+.0016*outer*upper;
      const xx=p.x+s*d.x*wide,yy=p.y+d.y*wide,zz=sample(xx,yy)??p.z;
      lashPositions.push(p.x,p.y,p.z+.0016,xx,yy,Math.max(p.z-.0015,zz)+.0017);
      const a=i*2,b=2*((i+1)%rim.length);lashIndex.push(a,b,b+1,a,b+1,a+1);
   }
   const lashGeo=new T.BufferGeometry();lashGeo.setAttribute('position',new T.Float32BufferAttribute(lashPositions,3));lashGeo.setIndex(lashIndex);lashGeo.computeVertexNormals();root.add(mesh('Physical eyelid ink '+s,lashGeo,0x251e21,true));
   root.add(surfaceStroke('Swept outer eyeliner '+s,[[sx(cx+.010),ey+.015,.0012],[sx(cx+.021),ey+.009,.0038],[sx(cx+.028),ey+.001,.0036],[sx(cx+.036),ey+.006,.0002]],(x,y)=>Math.max(seat(x,y)-.0008,depth(x,y)),0x251e21,.0011,28));
   root.add(surfaceStroke('Upper lid fold '+s,[[sx(cx-.018),ey+.023,.00015],[sx(cx-.006),ey+.034,.00065],[sx(cx+.011),ey+.028,.00065],[sx(cx+.021),ey+.021,.00015]],depth,0x97796d,.0009,28));
   for(const [i,z] of [.065,.069].entries())root.add(surfaceStroke('Outer lash '+s+i,[[sx(z-.004),ey+.006,.0018],[sx(z),ey+.008,.0014],[sx(z+.004),ey+.010,.0006],[sx(z+.007),ey+.012,.0001]],(x,y)=>depth(x,y)+.0008,0x30292a,.0013,16));
   root.add(surfaceStroke('Warm eyebrow '+s,[[sx(.025),1.604,.00045],[sx(.043),1.618,.0010],[sx(.061),1.617,.0010],[sx(.070),1.609,.0003]],depth,0x9e876c,.0011,32));
 }
 root.add(surfaceStroke('Small smiling mouth',[[-.012,1.516,.0002],[-.004,1.511,.00075], [.004,1.511,.00075],[.012,1.516,.0002]],depth,0x9e6854,.0014,28));
 root.add(surfaceStroke('Tiny nose shade',[[.001,1.545,.0002],[.003,1.543,.0006],[.002,1.541,.0007],[.001,1.541,.0002]],depth,0x99756a,.0011,20));
 return root;
}
