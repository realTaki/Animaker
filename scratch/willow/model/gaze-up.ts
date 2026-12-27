import * as T from 'three';
export const GAZE_UP='GazeUp';
/** A fixed physical role eye-seat chart. All optical layers share the same
 * upward chart translation and depth continuation; surfaces are actually
 * occluded by eyelid/skin. No view-angle, source pixel or shader movement.
 * The neutral eye-seat function is the existing role's authored closed
 * guide (only used offline for source authoring). */
export function attachGazeUp(root:T.Object3D,seat:(x:number,y:number)=>number|null,travel=.006){
 if(!Number.isFinite(travel)||travel<=0||travel>.006)throw Error('Gaze travel outside verified role range');
 const cx=.0467,ey=1.5658,ex=.0227;
 const chart=(side:number,x:number,y:number)=>{
  const t=T.MathUtils.clamp((side*x-cx)/ex,-1,1),arch=Math.pow(Math.max(0,1-t*t),.75),mid=ey+.003*t,v=T.MathUtils.clamp((y-mid+.0174*arch)/Math.max(.0001,.0418*arch),0,1),z=seat(x,y);
  if(z===null||!Number.isFinite(z))throw Error('Gaze outside actual role optical seat');return z-.0044+.0020*arch*Math.sin(Math.PI*v);
 };
 let count=0;
 root.traverse(o=>{
  if(!(o instanceof T.Mesh)||!/^(Iris dark limbus|Iris blue|Pupil|Lower iris blush|Upper specular light) [-]?1$/.test(o.name))return;
  const g=o.geometry,p=g.getAttribute('position'),m=g.morphAttributes.position??[],n=g.morphAttributes.normal??[];
  if(!g.index||!p||g.morphTargetsRelative||m.length!==n.length||m.some(a=>a.name===GAZE_UP))throw Error('Need actual indexed absolute optical endpoints');
  const s=o.name.endsWith('-1')?-1:1,data:number[]=[];
  for(let i=0;i<p.count;i++){
   const x=p.getX(i),y=p.getY(i),z=p.getZ(i),Y=y+travel,Z=z+chart(s,x,Y)-chart(s,x,y);data.push(x,Y,Z);
  }
  const target=new T.Float32BufferAttribute(data,3);target.name=GAZE_UP;
  const geom=new T.BufferGeometry();geom.setAttribute('position',target);geom.setIndex(g.index);geom.computeVertexNormals();geom.normalizeNormals();const normal=geom.getAttribute('normal').clone();normal.name=GAZE_UP;geom.dispose();
  g.morphTargetsRelative=false;(g.morphAttributes.position??=[]).push(target);(g.morphAttributes.normal??=[]).push(normal);o.updateMorphTargets();count++;
 });
 if(count!==10)throw Error('Expected both eyes and five actual optical layers');
}
export function setWillowGazeUp(root:T.Object3D,value:number){
 if(!Number.isFinite(value))throw Error('Invalid gaze weight');root.traverse(o=>{if(o instanceof T.Mesh&&o.morphTargetDictionary&&GAZE_UP in o.morphTargetDictionary)o.morphTargetInfluences![o.morphTargetDictionary[GAZE_UP]]=T.MathUtils.clamp(value,0,1);});
}
