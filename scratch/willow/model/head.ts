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
import {physicalExpressionHead,attachBlink} from './expression';
import {willowMandibularInk,willowNeckTone} from './jaw-rim';
import eyeStyle from '../profile/eye-style-profile.json';
import {attachCalmGaze} from './calm-gaze';
import {attachGazeUp} from './gaze-up';
import {willowEarArt} from '../profile/ear-art';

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
 const closedSample=projectedSampler(neutralHead(level,false));
 const root=new T.Group();root.name='Willow neutral head';const P=WILLOW_HEAD,expression=physicalExpressionHead(level,closedSample),g=expression.geometry,skin=mesh('Explicit low polygon head',g,P.skin);willowNeckTone(g);(skin.material as T.MeshStandardMaterial).vertexColors=true;
 root.add(skin,...expression.cavity,willowMandibularInk(g));
 const sample=projectedSampler(g),depth=(x:number,y:number)=>sample(x,y)??closedSample(x,y)??.07;
 const seat=(x:number,y:number)=>closedSample(x,y)??.07;
 const blinkSample=projectedSampler(expression.blink),blinkDepth=(x:number,y:number)=>blinkSample(x,y)??closedSample(x,y)??.07;
 const ear: EarForm=willowEarArt.form;
 for(const s of [1,-1]){
  const rot=willowEarArt.bodyYawDegrees*Math.PI/180,cr=Math.cos(rot),sr=Math.sin(rot);
  const field=(x:number,y:number,z:number)=>{const dx=Math.abs(x)-ear.center[0],dz=z-ear.center[2];return earField(ear,ear.center[0]+cr*dx+sr*dz,y,ear.center[2]-sr*dx+cr*dz)};
  const form=await carve(field,new T.Vector3(s>0?.066:-.134,1.515,-.038),new T.Vector3(s>0?.134:-.066,1.583,.043),.0025);
  const eg=new T.BufferGeometry();eg.setAttribute('position',new T.Float32BufferAttribute(form.position,3));eg.setAttribute('normal',new T.Float32BufferAttribute(form.normal,3));eg.setIndex(form.index);root.add(mesh('Auricle '+s,eg,P.skin));
  // Fixed anatomical oblique chart on the actual auricle. Unlike the old
  // outer-X-only lines this material feature follows an anterior/lateral
  // ear surface and is not invisible in a frontal view. No camera state.
  const a=willowEarArt.chartDegrees*Math.PI/180,c=Math.cos(a),d=Math.sin(a),ec=new T.Vector3(s*ear.center[0],0,ear.center[2]);
  const u=new T.Vector3(s*d,0,-c),n=new T.Vector3(s*c,0,d);
  const toChart=new T.Matrix4().set(u.x,0,u.z,-u.dot(ec),0,1,0,0,n.x,0,n.z,-n.dot(ec),0,0,0,1);
  const chart=eg.clone().applyMatrix4(toChart),earSample=projectedSampler(chart);
  for(const item of willowEarArt.curves){
    const ink=surfaceStroke(item.name+' '+s,item.controls,(x,y)=>{const z=earSample(x,y);if(z===null)throw Error('Ear art outside actual parent surface: '+item.name+' '+x+' '+y);return z;},willowEarArt.tone,willowEarArt.lift,40);
    ink.geometry.applyMatrix4(toChart.clone().invert());ink.geometry.computeVertexNormals();root.add(ink);
  }
  chart.dispose();

 }
 if(!optics)return root;
 // A surface-following, fixed optical iris/eyelid set; every mark is
 // anchored on the actual posed neutral head. No sprite or yaw correction.
 const ey=1.5658,cx=.0467,ex=.0227,opts=eyeStyle.parameters;
 const uvEye=(s:number,u:number,v:number,extra=0)=>{
  const t=2*u-1,x=s*(cx+ex*t),arch=Math.pow(Math.max(0,1-t*t),.75),mid=ey+.003*t;
  const y=mid+(-.0174+.0418*v)*arch,z=seat(x,y)-.0045+.0020*arch*Math.sin(Math.PI*v)+extra;
  return new T.Vector3(x,y,z);
 };
 const zEye=(s:number,x:number,y:number)=>{
  const t=Math.max(-1,Math.min(1,(s*x-cx)/ex)),arch=Math.pow(Math.max(0,1-t*t),.75),mid=ey+.003*t;
  const v=Math.max(0,Math.min(1,(y-mid+.0174*arch)/Math.max(.0001,.0418*arch)));
  return seat(x,y)-.0044+.0020*arch*Math.sin(Math.PI*v);
 };
 function disc(name:string,s:number,x0:number,y0:number,rx:number,ry:number,col:number,lift:number){
  return patch(name,48,7,(u,v)=>{const a=u*TAU,x=s*(x0+rx*v*Math.cos(a)),y=y0+ry*v*Math.sin(a);return new T.Vector3(x,y,zEye(s,x,y)+lift);},col);
 }
 for(const s of [1,-1]){
   root.add(patch('White of eye '+s,36,10,(u,v)=>uvEye(s,u,v),P.white));
   root.add(disc('Iris dark limbus '+s,s,cx,ey+.001,opts.limbusRx,opts.limbusRy,opts.limbusColor,.0007));
   // Actual portable vertex pigment on a stationary iris mesh, not a pair
   // of flat horizontal paint discs and not a camera-based shader.
   const iris=disc('Iris blue '+s,s,cx,ey+.0002,opts.irisRx,opts.irisRy,0xffffff,.0011);
   const irisP=iris.geometry.getAttribute('position'),pigment:number[]=[],bottom=new T.Color(opts.bottomRGB),top=new T.Color(opts.topRGB);
   for(let i=0;i<irisP.count;i++){const t=T.MathUtils.smoothstep(irisP.getY(i),ey-.015,ey+.017),c=bottom.clone().lerp(top,t);pigment.push(c.r,c.g,c.b);}
   iris.geometry.setAttribute('color',new T.Float32BufferAttribute(pigment,3));(iris.material as T.MeshBasicMaterial).vertexColors=true;root.add(iris);
   root.add(disc('Pupil '+s,s,cx,ey+.004,.00145,.0058,opts.pupilColor,.0016));
   root.add(disc('Lower iris blush '+s,s,cx,ey+opts.blushY,opts.blushRx,opts.blushRy,opts.blushColor,.0015));
   root.add(disc('Upper specular light '+s,s,cx-.0038,ey+.009,.0008,.0013,0xf8f9fe,.00195));
   const sx=(x:number)=>s*x;
   // The actual subdivided open boundary is the eyelid anchor. Draw a
   // narrow tapered 3D ribbon over its upper rim instead of painting a
   // floating eye-shaped polygon onto the cheek.
   const indices=g.index!.array,positions=g.getAttribute('position');
   const hits=new Map<string,{a:number,b:number,n:number}>();
   for(let j=0;j<indices.length;j+=3){const t=[indices[j],indices[j+1],indices[j+2]];for(let k=0;k<3;k++){const a=t[k],b=t[(k+1)%3],key=[Math.min(a,b),Math.max(a,b)].join(',');const old=hits.get(key);if(old)old.n++;else hits.set(key,{a,b,n:1})}}
   const rimIDs=new Set<number>();
   for(const {a,b,n} of hits.values())if(n===1&&positions.getY(a)>1.540&&positions.getY(b)>1.540&&s*positions.getX(a)>0&&s*positions.getX(b)>0){rimIDs.add(a);rimIDs.add(b);}
   const ordered=Array.from(rimIDs).map(i=>({i,p:new T.Vector3().fromBufferAttribute(positions,i)})).sort((a,b)=>Math.atan2((a.p.y-ey)/.019,(s*a.p.x-cx)/.0205)-Math.atan2((b.p.y-ey)/.019,(s*b.p.x-cx)/.0205));
   if(ordered.length<24)throw Error('Missing real eyelid boundary');
   function lid(endpoint:T.BufferAttribute,project:(x:number,y:number)=>number|null,closed=false){
    const lashPositions:number[]=[],lashIndex:number[]=[];
    for(let i=0;i<ordered.length;i++){
     const q=ordered[i],p=new T.Vector3().fromBufferAttribute(endpoint,q.i),d=new T.Vector2(s*q.p.x-cx,q.p.y-ey).normalize(),upper=Math.max(0,d.y),outer=Math.max(0,d.x);
     const openWidth=opts.lidMin+opts.lidUpper*Math.pow(upper,opts.lidUpperExponent)+opts.lidOuter*outer*Math.pow(upper,opts.lidOuterExponent),wide=closed?.58*openWidth:openWidth;
     const xx=p.x+s*d.x*wide,yy=p.y+d.y*wide,zz=project(xx,yy)??p.z;
     let inner=p.clone();
     if(closed){
      // The underlying skin slit stays safely nondegenerate. The actual
      // dark waterline follows the center of the two real aperture edges
      // and extends inward, resting physically above the skin/iris.
      const yz:number[][]=[];
      for(let j=0;j<ordered.length;j++){
       const a=new T.Vector3().fromBufferAttribute(endpoint,ordered[j].i),b=new T.Vector3().fromBufferAttribute(endpoint,ordered[(j+1)%ordered.length].i);
       if(p.x<Math.min(a.x,b.x)-1e-9||p.x>Math.max(a.x,b.x)+1e-9)continue;
       if(Math.abs(a.x-b.x)<1e-10){yz.push([a.y,a.z],[b.y,b.z]);continue;}
       const t=T.MathUtils.clamp((p.x-a.x)/(b.x-a.x),0,1);yz.push([T.MathUtils.lerp(a.y,b.y,t),T.MathUtils.lerp(a.z,b.z,t)]);
      }
      if(yz.length>=2){
       yz.sort((a,b)=>a[0]-b[0]);const lo=yz[0],hi=yz[yz.length-1];
       inner.y=.5*(lo[0]+hi[0])+.035*(p.y-.5*(lo[0]+hi[0]));
       inner.z=.5*(lo[1]+hi[1])+.035*(p.z-.5*(lo[1]+hi[1]))+.00035;
      }
     }
     lashPositions.push(inner.x,inner.y,inner.z+.0016,xx,yy,Math.max(p.z-.0015,zz)+.0017);
     const a=i*2,b=2*((i+1)%ordered.length);lashIndex.push(a,b,b+1,a,b+1,a+1);
    }
    const lashGeo=new T.BufferGeometry();lashGeo.setAttribute('position',new T.Float32BufferAttribute(lashPositions,3));lashGeo.setIndex(lashIndex);lashGeo.computeVertexNormals();return lashGeo;
   }
   const lashGeo=lid(positions as T.BufferAttribute,sample),closedLid=lid(expression.blink.getAttribute('position') as T.BufferAttribute,blinkSample,true);
   attachBlink(lashGeo,closedLid);root.add(mesh('Physical eyelid ink '+s,lashGeo,0x251e21,true));
   const foldControls=[[sx(cx-.016),ey+.024,.00015],[sx(cx-.005),ey+.031,.00065],[sx(cx+.010),ey+.027,.00055],[sx(cx+.017),ey+.023,.00015]];
   const fold=surfaceStroke('Upper lid fold '+s,foldControls,depth,0x97796d,.00065,28),closedFold=surfaceStroke('closed upper crease',foldControls.map(([x,y,w])=>[x,y-.012,w]),blinkDepth,0x97796d,.00065,28);
   attachBlink(fold.geometry,closedFold.geometry);root.add(fold);closedFold.geometry.dispose();(closedFold.material as T.Material).dispose();
   const browControls=[[sx(.028),1.598,.00035],[sx(.043),1.608,.00075],[sx(.059),1.607,.00065],[sx(.067),1.600,.0002]];
   const brow=surfaceStroke('Warm eyebrow '+s,browControls,depth,0x9e876c,.0008,32),closedBrow=surfaceStroke('closed seated brow',browControls,blinkDepth,0x9e876c,.0016,32);
   attachBlink(brow.geometry,closedBrow.geometry);root.add(brow);closedBrow.geometry.dispose();(closedBrow.material as T.Material).dispose();
 }
 root.add(surfaceStroke('Tiny nose shade',[[.001,1.543,.0002],[.002,1.5426,.0004],[.0018,1.5414,.0004],[.001,1.541,.0002]],depth,0xc59a86,.00065,20));
 attachCalmGaze(root);
 attachGazeUp(root,closedSample);
 return root;
}
