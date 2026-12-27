import * as T from 'three';
import dense from './head-neck-dense.json' with {type:'json'};
const key=(a,b)=>a<b?a+':'+b:b+':'+a;
function frontRing(labels){
 const map=new Map(labels.map((l,i)=>[l,i])),edges=new Map(),ring=dense.semanticRings.mandible,N=ring.length,path=[];
 for(const f of dense.faces)for(let i=0;i<f.length;i++){
  const k=key(f[i],f[(i+1)%f.length]);if(!edges.has(k))edges.set(k,dense.vertices.length+edges.size)
 }
 const label=(a,b)=>'e/'+[String(a),String(b)].sort().join('|');
 for(let u=-5;u<5;u++){
  const a=ring[(u+N)%N],b=ring[(u+1+N)%N],mid=edges.get(key(a,b));
  for(const k of ['v/'+a,label(a,mid),'v/'+mid,label(mid,b)]){if(!map.has(k))throw Error('Missing actual mandibular descendant');path.push(map.get(k))}
 }
 path.push(map.get('v/'+ring[5]));if(path.some(x=>x===undefined))throw Error('Missing mandibular ring');
 return path
}
export function applyJawInk(root,data,{radius=.0018,offset=.0011,color=0x674745}={}){
 if(!Number.isFinite(radius)||!Number.isFinite(offset)||radius<=0||offset<0||radius>.005||offset>.003)throw Error('Invalid fixed jaw ink dimensions');
 const head=root.children.find(x=>x.name==='head'),g=head.geometry,P=g.attributes.position,N=g.attributes.normal,ids=frontRing(data.high.labels);
 const actualEdges=new Set();for(let i=0;i<g.index.array.length;i+=3){const [a,b,c]=g.index.array.slice(i,i+3);actualEdges.add(key(a,b));actualEdges.add(key(b,c));actualEdges.add(key(c,a))}
 const points=ids.map(i=>new T.Vector3().fromBufferAttribute(P,i).addScaledVector(new T.Vector3().fromBufferAttribute(N,i).normalize(),offset)),path=new T.CurvePath();
 for(let i=1;i<ids.length;i++){if(!actualEdges.has(key(ids[i-1],ids[i])))throw Error('Actual mandibular ring disconnected');path.add(new T.LineCurve3(points[i-1],points[i]))}
 const steps=112,rad=6,G=new T.TubeGeometry(path,steps,radius,rad,false),a=G.attributes.position,v=new T.Vector3(),c=new T.Vector3();
 for(let i=0;i<=steps;i++){
  c.copy(path.getPointAt(i/steps));const x=i/steps,taper=Math.max(.08,Math.sin(Math.PI*x)**.5);
  for(let j=0;j<=rad;j++){const k=i*(rad+1)+j;v.fromBufferAttribute(a,k).sub(c).multiplyScalar(taper).add(c);a.setXYZ(k,v.x,v.y,v.z)}
 }
 a.needsUpdate=true;G.computeVertexNormals();G.computeBoundingSphere();
 const m=new T.Mesh(G,new T.MeshBasicMaterial({color,side:T.DoubleSide}));m.name='fixed mandibular surface rim';m.userData.region='face-anchor';root.add(m);return {mesh:m,path:ids,offset,radius};
}
