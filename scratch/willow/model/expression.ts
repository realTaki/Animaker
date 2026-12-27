import * as T from 'three';
import {subdivideMesh} from '../../../base/neutral-study/subdivide-quad.mjs';
import {geometryFromVertices} from '../../../base/neutral-study/indexed-surface.mjs';
import cage from '../profile/head-expression-cage.json';
import eyeSculpt from '../profile/eye-sculpt-deltas.json';
import jawSculpt from '../profile/jaw-sculpt-deltas.json';
import blinkSculpt from '../profile/blink-sculpt-deltas.json';
import closedSmileSculpt from '../profile/closed-smile-profile.json';

export const JOY='Joy';
export const BLINK='Blink';
export const CLOSED_SMILE='ClosedSmile';
/** Explicit role cage, ordinary Catmull-Clark, and corresponding positions.
 * The original neutral cage is still the immutable hair-binding reference.
 * This intentional topology revision has a real third semantic face opening. */
function endpoint(source:number[][],level:number,blink=false){
 let m={vertices:source.map(p=>p.slice()),faces:cage.faces.map(f=>f.slice())};
 for(const [i,dx,dy,dz] of jawSculpt.deltas){m.vertices[i][0]+=dx;m.vertices[i][1]+=dy;m.vertices[i][2]+=dz;}
 for(const [i,dx,dy,dz] of eyeSculpt.deltas){m.vertices[i][0]+=dx;m.vertices[i][1]+=dy;m.vertices[i][2]+=dz;}
 if(blink)for(const [i,dx,dy,dz] of blinkSculpt.deltas){m.vertices[i][0]+=dx;m.vertices[i][1]+=dy;m.vertices[i][2]+=dz;}
 for(let i=0;i<level;i++)m=subdivideMesh(m);
 const idx:number[]=[];for(const f of m.faces)for(let j=1;j+1<f.length;j++)idx.push(f[0],f[j],f[j+1]);
 const uv=Array.from({length:m.vertices.length},(_,i)=>[i%64/63,Math.floor(i/64)/Math.max(1,Math.ceil(m.vertices.length/64)-1)]).flat();
 return geometryFromVertices({vertexCount:m.vertices.length,indices:idx,uv},m.vertices.flat());
}
function attachJoy(g:T.BufferGeometry,joy:T.BufferAttribute){
 if(joy.count!==g.getAttribute('position').count)throw Error('Expression point identity mismatch');
 joy.name=JOY;g.morphTargetsRelative=false;g.morphAttributes.position=[joy];return g;
}
function actualMouthLoop(g:T.BufferGeometry,level:number){
 const ix=g.index!,p=g.getAttribute('position'),edges=new Map<string,{a:number,b:number,n:number}>();
 for(let i=0;i<ix.count;i+=3){const t=[ix.getX(i),ix.getX(i+1),ix.getX(i+2)];for(let k=0;k<3;k++){
   const a=t[k],b=t[(k+1)%3],key=[Math.min(a,b),Math.max(a,b)].join(',');
   const old=edges.get(key);if(old)old.n++;else edges.set(key,{a,b,n:1});
 }}
 const wanted=[...edges.values()].filter(e=>e.n===1&&[e.a,e.b].every(i=>p.getY(i)>1.48&&p.getY(i)<1.54&&p.getZ(i)>.09));
 const successors=new Map(wanted.map(e=>[e.a,e.b])),loop:number[]=[];
 let i=wanted[0]?.a;while(i!==undefined&&!loop.includes(i)){loop.push(i);i=successors.get(i);}
 if(loop.length!==wanted.length||i!==loop[0]||loop.length!==cage.mouthLoop.length*2**level)throw Error('Missing single physical mouth boundary: '+loop.length);
 return loop;
}
function rimPoints(position:T.BufferAttribute,loop:number[]){
 return loop.map(i=>new T.Vector3().fromBufferAttribute(position,i));
}
/** A continuous material-partitioned physical cavity, anchored exactly to the
 * subdivided skin opening. The inner patch shares the collar boundary, so
 * there is no screen plane, floating lip mark or hidden replacement mesh. */
function bowlGeometry(rim:T.Vector3[],upperTeeth:boolean[],joy:boolean,kind:'rim'|'pink'|'teeth'){
 const n=rim.length,center=rim.reduce((s,p)=>s.add(p),new T.Vector3()).multiplyScalar(1/n);
 const inside=rim.map(p=>new T.Vector3(T.MathUtils.lerp(center.x,p.x,.94),T.MathUtils.lerp(center.y,p.y,.94),p.z-.00095));
 // The top tooth band is an actual material partition of the connected
 // inner surface. Near-neutral it is very narrow but stays nondegenerate.
 const inset=joy?.73:.975;
 const inner=inside.map(p=>new T.Vector3(T.MathUtils.lerp(center.x,p.x,inset),T.MathUtils.lerp(center.y,p.y,inset),T.MathUtils.lerp(Math.min(...rim.map(q=>q.z))-.0062,p.z,inset)));
 const positions=(kind==='rim'?[...rim,...inside]:[...inside,...inner,new T.Vector3(center.x,center.y,Math.min(...rim.map(p=>p.z))-.0062)]).flatMap(p=>p.toArray());
 const idx:number[]=[];for(let i=0;i<n;i++){
  const k=(i+1)%n;
  if(kind==='rim'||(kind==='teeth')===upperTeeth[i])idx.push(k,i,i+n,k,i+n,k+n);
  if(kind==='pink')idx.push(k+n,i+n,2*n);
 }
 const g=new T.BufferGeometry();g.setAttribute('position',new T.Float32BufferAttribute(positions,3));g.setIndex(idx);g.computeVertexNormals();g.normalizeNormals();return g;
}
export function physicalExpressionHead(level=2,seatDepth?:(x:number,y:number)=>number|null){
 const g=endpoint(cage.neutral,level),happy=endpoint(cage.joy,level),blink=endpoint(cage.neutral,level,true),smile=closedSmileGeometry(g,seatDepth);
 if(g.index!.count!==happy.index!.count||!g.index!.array.every((v,i)=>v===happy.index!.array[i]))throw Error('Expression changed face correspondence');
 const rim=actualMouthLoop(g,level);if(!rim.every(i=>happy.getAttribute('position').getY(i)>1.48&&happy.getAttribute('position').getY(i)<1.54))throw Error('Expression aperture left anatomical domain');
 const neutralRim=rimPoints(g.getAttribute('position') as T.BufferAttribute,rim),joyRim=rimPoints(happy.getAttribute('position') as T.BufferAttribute,rim);
 const upperTeeth=joyRim.map((p,i)=>p.y>1.522&&joyRim[(i+1)%rim.length].y>1.522);
 if(!upperTeeth.some(Boolean))throw Error('Missing actual upper tooth band');
 const cavity=(['rim','pink','teeth'] as const).map(kind=>{
  const a=bowlGeometry(neutralRim,upperTeeth,false,kind),b=bowlGeometry(joyRim,upperTeeth,true,kind);
  attachJoy(a,b.getAttribute('position') as T.BufferAttribute);
  const closed=closedSmileGeometry(a,seatDepth);appendClosedSmile(a,closed,false);
  const colors={rim:0x895c51,pink:0xe4aa9f,teeth:0xffede0},names={rim:'Mouth inner lip rim',pink:'Mouth pink cavity',teeth:'Mouth upper tooth band'};
  const m=new T.Mesh(a,new T.MeshBasicMaterial({color:colors[kind],side:T.DoubleSide}));m.name=names[kind];return m;
 });
 attachJoy(g,happy.getAttribute('position') as T.BufferAttribute);
 const normal=happy.getAttribute('normal').clone();normal.name=JOY;g.morphAttributes.normal=[normal];
 attachBlink(g,blink);
 appendClosedSmile(g,smile,true);
 return {geometry:g,cavity,blink};
}
export function setWillowJoy(root:T.Object3D,value:number){
 root.traverse(o=>{if(o instanceof T.Mesh&&o.morphTargetDictionary&&JOY in o.morphTargetDictionary)o.morphTargetInfluences![o.morphTargetDictionary[JOY]]=T.MathUtils.clamp(value,0,1)});
}

/** Same indexed geometry correspondence for an absolute physical blink endpoint. */
export function attachBlink(g:T.BufferGeometry,blink:T.BufferGeometry){
 const p=blink.getAttribute('position').clone();if(p.count!==g.getAttribute('position').count||g.index?.count!==blink.index?.count||!g.index?.array.every((v,i)=>v===blink.index!.array[i]))throw Error('Blink changed indexed identity');
 p.name=BLINK;g.morphTargetsRelative=false;(g.morphAttributes.position??=[]).push(p);
 const n=blink.getAttribute('normal').clone();n.name=BLINK;(g.morphAttributes.normal??=[]).push(n);
}
export function setWillowBlink(root:T.Object3D,value:number){
 root.traverse(o=>{if(o instanceof T.Mesh&&o.morphTargetDictionary&&BLINK in o.morphTargetDictionary)o.morphTargetInfluences![o.morphTargetDictionary[BLINK]]=T.MathUtils.clamp(value,0,1)});
}

/** One spatial parameter map sampled on the same indexed head and every
 * connected mouth material partition. Identical seam positions are mapped
 * identically, including the hidden inner cavity. This is a fixed physical
 * deformation target, not an independent lip re-construction or raster patch. */
function closedSmileGeometry(g:T.BufferGeometry,seatDepth?:(x:number,y:number)=>number|null){
 const p=closedSmileSculpt.parameters,out=g.clone(),a=out.getAttribute('position');
 const fade=(v:number,inner:number,outer:number)=>1-T.MathUtils.smoothstep(v,inner,outer);
 for(let i=0;i<a.count;i++){
  const x=a.getX(i),y=a.getY(i),z=a.getZ(i),dy=y-p.centerY;
  const w=fade(Math.abs(x),p.innerX,p.outerX)*fade(Math.abs(dy),p.innerY,dy>0?p.outerYAbove:p.outerY)*T.MathUtils.smoothstep(z,p.backZ,p.frontZ);
  const xx=x*(1+w*(p.widthScale-1)),curve=p.cornerRise*Math.min(1.5,Math.abs(x/p.cornerX)**p.curvePower);
  const yy=y+w*((p.gapScale-1)*dy+curve);
  // Move along the same physically measured closed anatomical seat. The
  // original signed depth of every skin/lip/interior point is maintained.
  // The orbit is outside this mouth-local upper transition.
  const a0=seatDepth&&w>0?seatDepth(x,y):null,a1=seatDepth&&w>0?seatDepth(xx,yy):null;
  const zz=z+(a0!==null&&a1!==null?p.depthFollow*(a1-a0):0);
  a.setXYZ(i,xx,yy,zz);
 }out.computeVertexNormals();out.normalizeNormals();return out;
}
function appendClosedSmile(g:T.BufferGeometry,target:T.BufferGeometry,withNormals:boolean){
 const p=target.getAttribute('position').clone();if(p.count!==g.getAttribute('position').count||g.index?.count!==target.index?.count||!g.index?.array.every((v,i)=>v===target.index!.array[i]))throw Error('ClosedSmile changed indexed identity');
 p.name=CLOSED_SMILE;g.morphTargetsRelative=false;(g.morphAttributes.position??=[]).push(p);
 if(withNormals){const n=target.getAttribute('normal').clone();n.name=CLOSED_SMILE;(g.morphAttributes.normal??=[]).push(n);}
}
export function setWillowClosedSmile(root:T.Object3D,value:number){
 root.traverse(o=>{if(o instanceof T.Mesh&&o.morphTargetDictionary&&CLOSED_SMILE in o.morphTargetDictionary)o.morphTargetInfluences![o.morphTargetDictionary[CLOSED_SMILE]]=T.MathUtils.clamp(value,0,1)});
}
