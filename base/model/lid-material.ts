import {BufferGeometry,Float32BufferAttribute,Object3D,Material,Mesh,Vector3} from 'three';
import {triangleAnchor} from './triangle-surface';
/** Transfer the face's *lit material* and real per-vertex skin from the neutral
 * surface to the moving lid. Iris/lash pigments remain separate. Morph normals
 * are sampled at each posed location rather than lighting a shrinking 2D strip.
 * Input and lid use common bind-space, Y up, forward Z. */
export function bindLidSurface(parts:Object3D,neutral:BufferGeometry,skinMaterial:Material,accept:(i:number,g:BufferGeometry)=>boolean=()=>true){
 const hit=triangleAnchor(neutral,accept);const color=neutral.getAttribute('color'),n=neutral.getAttribute('normal');
 if(!color||!n)throw Error('A lit facial surface must have vertex colour and normals');
 const normal=new Vector3();
 parts.traverse(obj=>{const m=obj as Mesh;if(!m.isMesh||!['Upper eyelid skin','Lower eyelid skin'].includes(m.userData.role))return;
  m.material=skinMaterial;const g=m.geometry,sets=[g.getAttribute('position'),...(g.morphAttributes.position??[])],morphNormals=[];
  for(let j=0;j<sets.length;j++){const p=sets[j],ns:number[]=[],cs:number[]=[];
   for(let i=0;i<p.count;i++){const rel=j>0&&g.morphTargetsRelative,rest=sets[0];
    const h=hit(p.getX(i)+(rel?rest.getX(i):0),p.getY(i)+(rel?rest.getY(i):0));if(!h)throw Error('Eyelid outside shared skin surface');
    const v=(a:typeof color,k:number)=>h.ids.reduce((s,idx,t)=>s+h.weights[t]*a.getComponent(idx,k),0);
    normal.set(v(n,0),v(n,1),v(n,2)).normalize();
    // GLTFLoader reads normative *deltas* while raw Three authoring can
    // store absolute targets. Match whichever normal convention the part uses.
    if(rel){const r=g.getAttribute('normal');ns.push(normal.x-r.getX(i),normal.y-r.getY(i),normal.z-r.getZ(i));}
    else ns.push(normal.x,normal.y,normal.z);
    if(!j)cs.push(v(color,0),v(color,1),v(color,2));}
   const norm=new Float32BufferAttribute(ns,3);
   if(!j){g.setAttribute('normal',norm);g.setAttribute('color',new Float32BufferAttribute(cs,3));}else morphNormals.push(norm);
  }
  if(morphNormals.length)g.morphAttributes.normal=morphNormals;
 });
}
