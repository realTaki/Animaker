import * as T from 'three';
import {explicitGeometry} from './direct-mesh.mjs';
import sculpt from './head-neck-direct.json' with {type:'json'};
import {subdivideMesh} from '../../base/neutral-study/subdivide-quad.mjs';
const canvas=document.querySelector('canvas'),renderer=new T.WebGLRenderer({canvas,antialias:true,preserveDrawingBuffer:true});const scene=new T.Scene();scene.background=new T.Color('#f0eee9');
scene.add(new T.AmbientLight(0xffffff,2));const sun=new T.DirectionalLight(0xffffff,1.1);sun.position.set(-2,4,5);scene.add(sun);
const cam=new T.OrthographicCamera(-1,1,1,-1,.02,50);const root=new T.Group();scene.add(root);
function minAngle(A,B,C){
 const v=[A.distanceTo(B),B.distanceTo(C),C.distanceTo(A)];let q=180;
 for(let i=0;i<3;i++){const [a,b,c]=[v[i],v[(i+1)%3],v[(i+2)%3]];q=Math.min(q,Math.acos(Math.max(-1,Math.min(1,(b*b+c*c-a*a)/(2*b*c))))*180/Math.PI)}
 return q;
}
const original=explicitGeometry(sculpt,2,'direct'),relaxed=explicitGeometry(sculpt,2,'relaxed');
function angles(g){const p=g.attributes.position,idx=g.index.array,A=new T.Vector3(),B=new T.Vector3(),C=new T.Vector3(),out=[];for(let i=0;i<idx.length;i+=3){A.fromBufferAttribute(p,idx[i]);B.fromBufferAttribute(p,idx[i+1]);C.fromBufferAttribute(p,idx[i+2]);out.push(minAngle(A,B,C))}return out}
const origAng=angles(original),relaxAng=angles(relaxed);
function clear(){for(const o of [...root.children]){root.remove(o);o.geometry.dispose();o.material.dispose()}}
function surfaceAndWire(level,after=false,highlight=false,showTriangles=true){
 clear();
 let data=sculpt;for(let i=0;i<level;i++)data=subdivideMesh(data);
 let geo=level===2?(after?relaxed:original).clone():explicitGeometry(sculpt,level);
 const idx=geo.index.array,positions=geo.attributes.position;
 const non=geo.toNonIndexed(),colors=[],neutral=new T.Color('#dccdbe'),red=new T.Color('#d95a4e'),green=new T.Color('#47a685'),purple=new T.Color('#a078b6');
 for(let i=0;i<idx.length/3;i++){
  let c=neutral;if(highlight&&level===2){
   const pre=origAng[i]<10,post=relaxAng[i]<10;
   if(pre&&!post)c=after?green:red;
   else if(pre&&post)c=red;
   else if(!pre&&post)c=after?purple:neutral;
  }
  for(let j=0;j<3;j++)colors.push(c.r,c.g,c.b)
 }
 non.setAttribute('color',new T.Float32BufferAttribute(colors,3));
 // Opaque physically depth-tested surface first. Positive polygon offset gives
 // coplanar edge lines a stable depth separation, not transparent x-ray geometry.
 root.add(new T.Mesh(non,new T.MeshStandardMaterial({vertexColors:true,side:T.DoubleSide,roughness:1,polygonOffset:true,polygonOffsetFactor:1,polygonOffsetUnits:1})));
 const e=new Set(),line=[];const faces=level===2&&showTriangles?Array.from({length:idx.length/3},(_,i)=>Array.from(idx.slice(i*3,i*3+3))):data.faces;
 for(const f of faces)for(let i=0;i<f.length;i++){const a=f[i],b=f[(i+1)%f.length],key=a<b?a+':'+b:b+':'+a;if(e.has(key))continue;e.add(key);line.push(positions.getX(a),positions.getY(a),positions.getZ(a),positions.getX(b),positions.getY(b),positions.getZ(b))}
 const w=new T.BufferGeometry();w.setAttribute('position',new T.Float32BufferAttribute(line,3));root.add(new T.LineSegments(w,new T.LineBasicMaterial({color:level===2?0x514641:0x322923,depthTest:true,depthWrite:false})));
 geo.dispose();return {vertices:positions.count,faces:faces.length,edges:e.size};
}
function draw(level,after,yaw,size=650,span=1.34,target=[0,.44,0],highlight=false,showTriangles=true,pitch=0){
 const stats=surfaceAndWire(level,after,highlight,showTriangles);
 const a=yaw*Math.PI/180,b=pitch*Math.PI/180,at=new T.Vector3(...target);
 cam.position.set(5*Math.sin(a)*Math.cos(b),5*Math.sin(b),5*Math.cos(a)*Math.cos(b)).add(at);cam.lookAt(at);cam.left=-span/2;cam.right=span/2;cam.top=span/2;cam.bottom=-span/2;cam.updateProjectionMatrix();
 renderer.setSize(size,size,false);renderer.render(scene,cam);return {png:renderer.domElement.toDataURL('image/png'),stats}
}
function badReport(){
 const p=original.attributes.position,ix=original.index.array,changed=[];
 for(let i=0;i<origAng.length;i++)if(origAng[i]<10&&relaxAng[i]>=10) {
  const c=new T.Vector3();for(let j=0;j<3;j++)c.add(new T.Vector3().fromBufferAttribute(p,ix[i*3+j]));c.divideScalar(3);
  changed.push({tri:i,pre:origAng[i],post:relaxAng[i],center:c.toArray()});
 }
 return {changed,preBad:origAng.filter(q=>q<10).length,postBad:relaxAng.filter(q=>q<10).length}
}
window.topologyStudy={draw,badReport};draw(0,false,0)
