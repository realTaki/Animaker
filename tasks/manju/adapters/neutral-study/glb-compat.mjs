import * as T from 'three';
// glTF only describes front-face culling and doubleSided. A Three.js
// BackSide mesh (inverted-hull toon outline) must physically reverse face
// winding and normals before export to preserve intended culling.
export function bakePortableBackfaces(root){
 let count=0;
 root.traverse(o=>{
  if(!o.isMesh)return;
  const materials=Array.isArray(o.material)?o.material:[o.material];if(!materials.some(m=>m.side===T.BackSide))return;
  if(materials.length!==1)throw Error('Split mixed-side material mesh before portable backface conversion');
  const g=o.geometry.clone(),old=g.index?.array;
  let I=old?new old.constructor(old):new Uint32Array(Array.from({length:g.attributes.position.count},(_,i)=>i));
  if(I.length%3)throw Error('Expected triangle mesh for backface conversion');for(let i=0;i<I.length;i+=3){const a=I[i+1];I[i+1]=I[i+2];I[i+2]=a}
  g.setIndex(new T.BufferAttribute(I,1));
  const n=g.attributes.normal;if(n)for(let i=0;i<n.count;i++)n.setXYZ(i,-n.getX(i),-n.getY(i),-n.getZ(i));else g.computeVertexNormals();
  const mat=materials[0].clone();mat.side=T.FrontSide;o.geometry=g;o.material=mat;count++;
 });return count
}
