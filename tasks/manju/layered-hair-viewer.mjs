import * as T from 'three';
import {makeHairStudy} from './layered-hair.mjs';
const scene=new T.Scene();scene.background=new T.Color('#ede8e2');scene.add(new T.AmbientLight(0xfffaf9,1.79));const sun=new T.DirectionalLight(0xfff4ec,1.55);sun.position.set(-2,4,4);scene.add(sun);const fill=new T.DirectionalLight(0xffefe7,1.4);fill.position.set(3,1,2);scene.add(fill);
const r=new T.WebGLRenderer({canvas:document.querySelector('canvas'),antialias:true,preserveDrawingBuffer:true}),cam=new T.OrthographicCamera(-1,1,1,-1,.02,50);
const data=makeHairStudy(),{old,new:current,records,groups}=data;scene.add(old,current);const wireRoot=new T.Group();current.add(wireRoot);const wireGroups={};for(const k of Object.keys(groups)){const m=new T.Group();m.name='actual '+k+' wire';wireRoot.add(m);wireGroups[k]=m}
for(const q of records){
 const colors={scalp:0xada8a2,inner:0xc5bcae,lining:0xc8a4ac,outer:0xb7b8c3},G=q.mesh.geometry.clone(),solid=new T.Mesh(G,new T.MeshStandardMaterial({color:colors[q.layer],side:T.FrontSide,roughness:1,polygonOffset:true,polygonOffsetFactor:1,polygonOffsetUnits:1}));wireGroups[q.layer].add(solid);
 const E=new Set(),l=[];for(const f of q.data.faces)for(let i=0;i<f.length;i++){const a=f[i],b=f[(i+1)%f.length],k=a<b?a+':'+b:b+':'+a;if(E.has(k))continue;E.add(k);l.push(...q.data.vertices[a],...q.data.vertices[b])}
 const g=new T.BufferGeometry().setAttribute('position',new T.Float32BufferAttribute(l,3)); wireGroups[q.layer].add(new T.LineSegments(g,new T.LineBasicMaterial({color:0x342d3a,depthTest:true,depthWrite:false})));
}
function draw(mode,yaw,size=680,span=2.35,mid=.05){
 old.visible=mode==='old';current.visible=!old.visible;
 const wire=mode.startsWith('wire'),stage=mode.replace('wire-','');data.root.visible=!wire;wireRoot.visible=wire;
 for(const k of ['scalp','inner','lining','outer']){
  const visible=stage==='outer'||stage==='scalp'&&k==='scalp'||stage==='inner'&&k!=='outer'||stage==='lining'&&(k==='scalp'||k==='lining');
  groups[k].visible=visible;wireGroups[k].visible=visible;
 }
 const a=yaw*Math.PI/180;cam.position.set(5*Math.sin(a),mid,5*Math.cos(a));cam.lookAt(0,mid,0);cam.left=-span/2;cam.right=span/2;cam.top=span/2;cam.bottom=-span/2;cam.updateProjectionMatrix();
 r.setSize(size,size,false);r.render(scene,cam);return r.domElement.toDataURL('image/png')
}
// Diagnostic raster of the real visible surface. Each solid gets a unique
// fixed color, allowing a visible silhouette defect to be traced back to
// its actual authored part (no replacement shape or projected feature).
function partId(yaw,size=680,span=2.35,mid=.05){
 const original=[],hidden=[],palette=[];
 for(const [i,q] of records.entries()){
  const hex=((37*i+29)%220+20)*65536+((83*i+17)%220+20)*256+((17*i+113)%220+20);
  original.push([q.mesh,q.mesh.material]);q.mesh.material=new T.MeshBasicMaterial({color:hex});palette.push({name:q.name,rgb:[hex>>16,hex>>8&255,hex&255]});
 }
 const set=new Set(records.map(q=>q.mesh));data.root.traverse(o=>{if(o.isMesh&&!set.has(o)){hidden.push([o,o.visible]);o.visible=false}});
 const png=draw('outer',yaw,size,span,mid);
 for(const [o,v] of hidden)o.visible=v;for(const [o,m] of original){o.material.dispose();o.material=m}
 return {png,palette};
}
window.hairLayers={draw,partId,stats:data.stats};draw('outer',0)
