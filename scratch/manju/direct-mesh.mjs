import * as T from 'three';
import {makeBust} from './model.mjs';
import {subdivideMesh} from '../../base/neutral-study/subdivide-quad.mjs';
import {projectedSampler} from '../../base/neutral-study/projected-anchor.mjs';
import seed from './head-neck-coarse-seed.json' with {type:'json'};
import sculpt from './head-neck-direct.json' with {type:'json'};
import dense from './head-neck-dense.json' with {type:'json'};
import {REFINED_POSITIONS} from './refined-positions.mjs';
import {DENSE_POSITIONS} from './dense-position.mjs';
import {RELAXED_POSITIONS} from './relaxed-position.mjs';
const sat=x=>Math.max(0,Math.min(1,x)),ga=(x,y,a,b,s,t)=>Math.exp(-.5*(((x-a)/s)**2+((y-b)/t)**2));
function pigment(x,y,z){
 const a=Math.atan2(x,z+.025),q=Math.cos(a);
 const blush=(.20*ga(Math.abs(x),y,.222,.238,.071,.048)+.25*ga(x,y,0,.246,.038,.026))*Math.max(0,q);
 const low=y<.25+.098*(1-q)?sat((.27+.089*(1-q)-y)*25):0;
 const sh=sat(low*sat((-q+.13)*1.65)*.68+sat(-x-.25)*.18);
 const col=new T.Color(0xffe0cf).lerp(new T.Color(0xea9e9c),sat(blush+sh));
 if(y<.115){const w=sat((.115-y)/.11),shade=sat((y+.18)*9)*(.50+.45*(1-q)/2);col.lerp(new T.Color(0xffe0cf).lerp(new T.Color(0xcf8a84),shade),w)}
 return col;
}
export function explicitGeometry(mesh,level=2,refinedKey=null){
 let data=mesh;for(let i=0;i<level;i++)data=subdivideMesh(data);
 if(level===2&&refinedKey){const bytes=Uint8Array.from(atob(refinedKey==='dense'?DENSE_POSITIONS:refinedKey==='relaxed'?RELAXED_POSITIONS:REFINED_POSITIONS[refinedKey]),c=>c.charCodeAt(0));const v=new DataView(bytes.buffer);if(bytes.length!==data.vertices.length*12)throw Error('Refined vertex topology mismatch');data={faces:data.faces,vertices:data.vertices.map((_,i)=>[v.getFloat32(i*12,true),v.getFloat32(i*12+4,true),v.getFloat32(i*12+8,true)])};}
 const pos=data.vertices.flat(),ix=[],colors=[];
 for(const p of data.vertices){const c=pigment(...p);colors.push(c.r,c.g,c.b)}
 for(const f of data.faces)for(let j=1;j<f.length-1;j++)ix.push(f[0],f[j],f[j+1]);
 const g=new T.BufferGeometry();g.setAttribute('position',new T.Float32BufferAttribute(pos,3));g.setAttribute('color',new T.Float32BufferAttribute(colors,3));g.setIndex(ix);
 g.computeVertexNormals();g.computeBoundingSphere();return g;
}
export function makeExplicitBust(kind='sculpt',{clothes=true,eyeStyle='default'}={}){
 const root=makeBust({shape:'sculpt',hair:false,clothes,connected:true,eyeStyle});
 const old=root.children.find(o=>o.name==='head'),oldOutline=root.children.find(o=>o.name==='head / silhouette');
 const g=explicitGeometry(kind==='seed'?seed:kind==='dense'?dense:sculpt,2,kind==='seed'?'seed':kind==='relaxed'?'relaxed':kind==='dense'?'dense':'direct');
 const name='head';
 const obj=new T.Mesh(g,new T.MeshBasicMaterial({vertexColors:true,side:T.DoubleSide}));obj.name=name;obj.userData.region='head-neck';
 const outline=g.clone(),v=outline.attributes.position,n=outline.attributes.normal;
 for(let i=0;i<v.count;i++)v.setXYZ(i,v.getX(i)+.004*n.getX(i),v.getY(i)+.004*n.getY(i),v.getZ(i)+.004*n.getZ(i));
 const ink=new T.Mesh(outline,new T.MeshBasicMaterial({color:0x2c1c27,side:T.BackSide}));ink.name='head / silhouette';ink.userData.region='head-neck';
 const oldFront=projectedSampler(old.geometry),newFront=projectedSampler(g);
 const oldSide={};const newSide={};
 for(const sign of [-1,1]){oldSide[sign]=projectedSampler(old.geometry,[2,1,0],sign);newSide[sign]=projectedSampler(g,[2,1,0],sign)}
 root.updateMatrixWorld(true);
 const q=new T.Vector3();
 for(const part of root.children.filter(o=>o.userData.region==='face-anchor')){
  const m=part.matrixWorld.clone(),inv=m.clone().invert(),p=part.geometry.attributes.position,ear=/(sloped ear pinna|partial ear rim|inner helix) (-?1)$/.exec(part.name);
  let missing=0;
  for(let i=0;i<p.count;i++){
   q.fromBufferAttribute(p,i).applyMatrix4(m);
   if(ear){let sign=Number(ear[2]),before=oldSide[sign](q.z,q.y),after=newSide[sign](q.z,q.y);if(before===null||after===null)missing++;else q.x+=after-before}
   else {let before=oldFront(q.x,q.y),after=newFront(q.x,q.y);if(before===null||after===null)missing++;else q.z+=after-before}
   q.applyMatrix4(inv);p.setXYZ(i,q.x,q.y,q.z)
  }
  part.userData.anchorMissing=missing;p.needsUpdate=true;part.geometry.computeVertexNormals();part.geometry.computeBoundingSphere();
 }
 root.remove(old,oldOutline);root.add(obj,ink);return root;
}
