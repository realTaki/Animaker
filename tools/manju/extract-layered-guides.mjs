import * as T from 'three';
import {makeBust} from '../../reference/manju/model.mjs';
import {writeFile} from 'node:fs/promises';
const root=makeBust({shape:'sculpt',hair:true,clothes:false,connected:true});root.updateMatrixWorld(true);
const parse=(o,u,v,i,j)=>new T.Vector3().fromBufferAttribute(o.geometry.attributes.position,j*(u+1)+i).applyMatrix4(o.matrixWorld);
const old=root.children.find(o=>o.name==='root-to-tip crown and mantle'),rose=root.children.find(o=>o.name==='inside rose curtain'),out={schema:'animaker-manju-layered-hair-guide-v1',source:'our frozen R7 authored hair 3D rails, restructured',scalp:{rings:[]},ribbons:[]};
function p(o,U,V,u,v){const x=u*U,y=v*V,i=Math.floor(x),j=Math.floor(y),dx=x-i,dy=y-j,l=Math.max(0,Math.min(U,i)),r=Math.max(0,Math.min(U,i+1));return parse(o,U,V,l,Math.max(0,Math.min(V,j))).lerp(parse(o,U,V,r,Math.max(0,Math.min(V,j))),dx).lerp(parse(o,U,V,l,Math.max(0,Math.min(V,j+1))).lerp(parse(o,U,V,r,Math.max(0,Math.min(V,j+1))),dx),dy)}
const norm=v=>v.toArray();const rnd=v=>v.toArray().map(x=>Number(x.toFixed(6)));
function wrap(u){return (u%1+1)%1}
for(let j=0;j<=18;j++){
 const t=.48+.52*j/18,row=[];
 for(let i=0;i<64;i++)row.push(rnd(p(old,192,100,i/64,t)));
 out.scalp.rings.push(row)
}
// Underlayers are genuine individual root-to-tip pieces; broad cloth-like
// old shell is no longer rendered. Overlap of inner sections is intentional.
for(let k=0;k<19;k++){
 const a=(k+.4)/19,theta=2*Math.PI*a,normal=[Math.sin(theta),0,Math.cos(theta)],rows=[];
 const width=(.56+.08*Math.sin(k*1.8))/19,slant=.012*Math.sin(k*2.1),tip=.06+.05*(1+Math.sin(k*1.3))*.5;
 for(let j=0;j<=12;j++){
  const t=j/12,v=1-(1-tip)*t,mid=a+slant*t*t,scale=Math.max(.025,Math.min(1,t*5)*(1-.92*Math.max(0,(t-.83)/.17)**1.5)),u=width*scale;
  let A=p(old,192,100,wrap(mid-u),v),B=p(old,192,100,wrap(mid+u),v);
  // Actual independent volume and visible overlapping tips taper from roots.
  const n=new T.Vector3(...normal);A.addScaledVector(n,-.007+.012*Math.sin(k*.9+t*Math.PI)*t);B.addScaledVector(n,-.007+.012*Math.sin(k*.9+t*Math.PI)*t);
  if(A.distanceTo(B)<.0005)B.add(new T.Vector3(.0005,0,0));rows.push([rnd(A),rnd(B)])
 }
 out.ribbons.push({name:'inner crown overlap '+k,layer:'inner',rows,normal,depth:.017,color:[0x483f4d,0x4c4251,0x4a4250][k%3]})
}
for(let k=0;k<12;k++){
 const a=(k+.5)/12,center=(1.74+(2*Math.PI-3.48)*a),normal=[Math.sin(center),0,Math.cos(center)],rows=[],width=(.58+.08*Math.sin(k*2.1))/12;
 for(let j=0;j<=12;j++){
  const t=j/12,v=1-t,mid=a+.016*Math.sin(k*2)*t*t,scale=Math.max(.018,Math.min(1,t*5)*(1-.98*Math.max(0,(t-.80)/.20)**1.5)),u=width*scale;
  const A=p(rose,100,60,Math.max(0,mid-u),v),B=p(rose,100,60,Math.min(1,mid+u),v);
  if(A.distanceTo(B)<.0005)B.x+=.0005;rows.push([rnd(A),rnd(B)])
 }
 out.ribbons.push({name:'inner rose curtain ribbon '+k,layer:'lining',rows,normal,depth:.018,color:[0xcb7c93,0xd88a9f,0xc9748c][k%3]})
}
// Retrieve already authored two rails from the old 25x53 lofts. Their
// root/tip and asymmetric side/back paths are real object-space data.
for(const group of root.children.filter(o=>o.isGroup)){
 const s=group.children.find(x=>x.name.endsWith(' solid'));if(!s||s.geometry.attributes.position.count!==25*53)continue;
 if(group.name.startsWith('temple seam'))continue;const rows=[],normal=new T.Vector3(),depth=[];
 for(let j=0;j<=52;j+=4){
  const A=parse(s,24,52,0,j),B=parse(s,24,52,12,j),C=parse(s,24,52,6,j),N=C.clone().sub(A.clone().add(B).multiplyScalar(.5));if(N.length()>.001)normal.add(N.clone().normalize()),depth.push(N.length());
  if(A.distanceTo(B)<.0004)B.x+=.0004;rows.push([rnd(A),rnd(B)])
 }
 normal.normalize();if(!Number.isFinite(normal.x)||normal.lengthSq()<.9)normal.set(0,0,1);
 const lining=group.name.startsWith('rose');const layer=lining?'lining':'outer';
 const d0=depth.sort((a,b)=>a-b)[Math.floor(depth.length*.65)]||.013;
 out.ribbons.push({name:group.name,layer,rows,normal:rnd(normal),depth:Math.max(.005,d0),color:s.material.color.getHex(),accent:!lining});
}
// A real crowned stray is another closed ribbon, not a projected stroke.
const ahoge=root.children.find(x=>x.name==='crown ahoge'),rows=[],normal=new T.Vector3();
for(let j=0;j<=32;j+=4){
 const A=parse(ahoge,16,32,0,j),B=parse(ahoge,16,32,8,j),C=parse(ahoge,16,32,4,j),N=C.clone().sub(A.clone().add(B).multiplyScalar(.5));if(N.length()>.001)normal.add(N.normalize());if(A.distanceTo(B)<.0004)B.x+=.0004;rows.push([rnd(A),rnd(B)])
}
out.ribbons.push({name:'crown stray',layer:'outer',rows,normal:rnd(normal.normalize()),depth:.010,color:0x4c4357,accent:true});
await writeFile(process.argv[2],JSON.stringify(out));console.log({scalpRows:out.scalp.rings.length,layers:Object.fromEntries(['inner','lining','outer'].map(k=>[k,out.ribbons.filter(x=>x.layer===k).length])),ribbons:out.ribbons.length})
