import * as T from 'three';
/** A fixed anatomical lower-jaw guide. Angle is merely an object-space
 * radial coordinate around the cranium, independent of camera or pose.
 * Sample the ACTUAL source mesh, retain triangle and barycentric anchors.
 * The mark is a very thin attached physical ribbon, and every morph is
 * constructed from corresponding indexed surface triangles. */
type Anchor={ids:[number,number,number];weights:T.Vector3};
export function willowMandibularInk(g:T.BufferGeometry){
 const p=g.getAttribute('position') as T.BufferAttribute,n=g.getAttribute('normal') as T.BufferAttribute;
 const targetP=(g.morphAttributes.position??[]) as T.BufferAttribute[],targetN=(g.morphAttributes.normal??[]) as T.BufferAttribute[];
 if(!g.index||!p||!n||targetP.length!==targetN.length)throw Error('Need actual corresponding indexed head and normals');
 const M=new T.Mesh(g,new T.MeshBasicMaterial({side:T.DoubleSide}));M.updateMatrixWorld(true);
 const ray=new T.Raycaster();ray.near=.001;ray.far=.50;
 const anchors:Anchor[]=[],idx:number[]=[],count=112,range=.87;
 for(let j=0;j<=count;j++){
  const a=(2*j/count-1)*range,t=Math.abs(a)/1.47;
  // Rounded chin at center, rising continuously to the mandibular corner.
  // Fade before the independently modelled ears.
  const y=1.472+.063*Math.pow(Math.sin(t*Math.PI/2),2.48);
  const width=.00071*Math.max(.075,1-T.MathUtils.smoothstep(Math.abs(a),.36,range));
  const dir=new T.Vector3(Math.sin(a),0,Math.cos(a));
  for(const h of [-1,1]){
   ray.set(dir.clone().multiplyScalar(.34).setY(y+h*width),dir.clone().negate());
   const hit=ray.intersectObject(M,false)[0];if(!hit?.face)throw Error('Missing physical mandibular surface');
   const ids:[number,number,number]=[hit.face.a,hit.face.b,hit.face.c];
   const q=ids.map(i=>new T.Vector3().fromBufferAttribute(p,i));
   const w=T.Triangle.getBarycoord(hit.point,q[0],q[1],q[2],new T.Vector3());
   if(!w||![w.x,w.y,w.z].every(x=>Number.isFinite(x)&&x>=-1e-4))throw Error('Invalid mandibular surface barycentric anchor');
   anchors.push({ids,weights:w});
  }
  if(j){const i=2*(j-1);idx.push(i,i+2,i+1,i+1,i+2,i+3);}
 }
 function sample(P:T.BufferAttribute,N:T.BufferAttribute){
  const out:number[]=[];
  for(const a of anchors){
   const point=new T.Vector3(),normal=new T.Vector3();
   a.ids.forEach((id,k)=>{const w=a.weights.getComponent(k);point.addScaledVector(new T.Vector3().fromBufferAttribute(P,id),w);normal.addScaledVector(new T.Vector3().fromBufferAttribute(N,id),w);});
   if(normal.lengthSq()<1e-8)throw Error('Invalid physical mandibular normal');
   point.addScaledVector(normal.normalize(),.00072);out.push(...point.toArray());
  }
  const s=new T.BufferGeometry();s.setAttribute('position',new T.Float32BufferAttribute(out,3));s.setIndex(idx);s.computeVertexNormals();s.normalizeNormals();return s;
 }
 const out=sample(p,n);out.morphTargetsRelative=false;out.morphAttributes.position=[];out.morphAttributes.normal=[];
 for(let i=0;i<targetP.length;i++){
  const s=sample(targetP[i],targetN[i]),P=s.getAttribute('position') as T.BufferAttribute,N=s.getAttribute('normal') as T.BufferAttribute;
  P.name=targetP[i].name;N.name=P.name;out.morphAttributes.position.push(P);out.morphAttributes.normal.push(N);
 }
 M.material.dispose();
 const ink=new T.Mesh(out,new T.MeshBasicMaterial({color:0x654d40,side:T.DoubleSide}));ink.name='Fixed mandibular ink';return ink;
}
/** A low-contrast physically localized neck pigment. White everywhere
 * outside the actual lower jaw junction; it multiplies the skin color in
 * the ordinary glTF material, no project-specific shader. */
export function willowNeckTone(g:T.BufferGeometry){
 const p=g.getAttribute('position'),n=g.getAttribute('normal'),col:number[]=[];
 const smooth=T.MathUtils.smoothstep,dark=new T.Color(0xffe3d0),warm=new T.Color(0xd9ad9c);
 const ratio=[warm.r/dark.r,warm.g/dark.g,warm.b/dark.b];
 for(let i=0;i<p.count;i++){
  const y=p.getY(i),z=p.getZ(i),ny=n.getY(i);
  const w=.34*smooth(y,1.435,1.462)*(1-smooth(y,1.467,1.480))*(1-smooth(z,.058,.091))*smooth(z,-.018,.028);
  const sub=.22*(1-smooth(ny,-.54,-.08))*smooth(z,.048,.085)*smooth(y,1.450,1.467)*(1-smooth(y,1.472,1.484));
  const blend=Math.max(w,sub);col.push(...ratio.map(r=>1+(r-1)*blend));
 }
 g.setAttribute('color',new T.Float32BufferAttribute(col,3));
}
