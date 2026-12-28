import type {BufferAttribute,BufferGeometry} from 'three';
type V3=[number,number,number];
export type RestFrameMap=(x:number,y:number,z:number,nx:number,ny:number,nz:number)=>[V3,V3];

/** Transport indexed rest geometry and its absolute/relative morph targets by
 * one rest-frame map. Attribute channels and triangle connectivity are kept;
 * normals are supplied by the caller's local inverse-transpose Jacobian. */
export function mapRestGeometry(g:BufferGeometry,frame:RestFrameMap){
 const p=g.getAttribute('position') as BufferAttribute,n=g.getAttribute('normal') as BufferAttribute;
 if(!p||!n||p.itemSize!==3||n.itemSize!==3||p.count!==n.count)throw Error('Rest map requires matching position and normal triples');
 const mp=g.morphAttributes.position as BufferAttribute[]|undefined,mn=g.morphAttributes.normal as BufferAttribute[]|undefined;
 if(mn?.length && mn.length!==mp?.length)throw Error('Unmatched morph normal and position targets');
 for(const a of [...mp??[],...mn??[]])if(a.itemSize!==3||a.count!==p.count)throw Error('Incomplete rest morph target');
 for(let i=0;i<p.count;i++){
  const x=p.getX(i),y=p.getY(i),z=p.getZ(i),nx=n.getX(i),ny=n.getY(i),nz=n.getZ(i);
  const [v,N]=frame(x,y,z,nx,ny,nz);
  for(let j=0;j<(mp?.length??0);j++){const k=mp![j],other=mn?.[j],rel=g.morphTargetsRelative;
   const V=other?[other.getX(i),other.getY(i),other.getZ(i)]:[nx,ny,nz];
   const [q,Q]=frame(k.getX(i)+(rel?x:0),k.getY(i)+(rel?y:0),k.getZ(i)+(rel?z:0),
     V[0]+(other&&rel?nx:0),V[1]+(other&&rel?ny:0),V[2]+(other&&rel?nz:0));
   k.setXYZ(i,q[0]-(rel?v[0]:0),q[1]-(rel?v[1]:0),q[2]-(rel?v[2]:0));
   if(other)other.setXYZ(i,Q[0]-(rel?N[0]:0),Q[1]-(rel?N[1]:0),Q[2]-(rel?N[2]:0));
  }
  p.setXYZ(i,...v);n.setXYZ(i,...N);
 }
 for(const a of [p,n,...mp??[],...mn??[]])a.needsUpdate=true;
 g.computeBoundingBox();g.computeBoundingSphere();
}
