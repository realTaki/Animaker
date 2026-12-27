import assert from 'node:assert/strict';
import * as T from 'three';
import {createHash} from 'node:crypto';
import {makeOrbitalGeometry,makeOrbitalBust,meshGeometry} from '../../reference/manju/semantic-face.mjs';
import {bakePortableBackfaces} from '../../base/neutral-study/glb-compat.mjs';
import {topologyReport} from '../../base/neutral-study/semantic-patch.mjs';
import {GLTFExporter} from 'three/addons/exporters/GLTFExporter.js';
import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js';
import {mkdir,writeFile} from 'node:fs/promises';import {join} from 'node:path';
const hash=a=>createHash('sha256').update(Buffer.from(a.buffer,a.byteOffset,a.byteLength)).digest('hex');
const V=p=>new T.Vector3(...p);
function sampleBoundary(data,kind){const lists=data.report.boundaryLoops.filter(l=>l.labels.some(q=>q.includes(kind)));const m=new Map(data.high.labels.map((l,i)=>[l,data.high.vertices[i]]));return lists.map(l=>{
 const v=l.labels.map(k=>m.get(k)),X=v.map(p=>p[0]),Y=v.map(p=>p[1]);return {width:Math.max(...X)-Math.min(...X),height:Math.max(...Y)-Math.min(...Y),depth:Math.max(...v.map(p=>p[2]))-Math.min(...v.map(p=>p[2]))}
})}
let hist;
for(const [name,opts] of [['neutral',{}],['blink',{eyeOpen:.28}],['mouth',{mouthOpen:2}]]){
 const {root,data}=makeOrbitalBust({...opts,withMouth:true,withEars:true});
 const skin=root.children.find(x=>x.name==='head'),g=skin.geometry,ix=g.index.array,p=g.attributes.position;
 const t=hash(ix);if(hist)assert.equal(t,hist.topology);
 assert.equal(data.report.components,1);assert.equal(data.report.nonManifold,0);assert.equal(data.report.misoriented,0);
 assert.deepEqual(data.report.boundaryLoops.map(x=>x.count).sort((a,b)=>a-b),[32,64,64,96]);
 const ea=sampleBoundary(data,'eye'),ma=sampleBoundary(data,'mouth')[0];assert.equal(ea.length,2);
 let min=Infinity,deg=0;for(let i=0;i<ix.length;i+=3){
  const a=new T.Vector3().fromBufferAttribute(p,ix[i]),b=new T.Vector3().fromBufferAttribute(p,ix[i+1]),c=new T.Vector3().fromBufferAttribute(p,ix[i+2]);
  const d=b.sub(a).cross(c.sub(a)).length()*.5;min=Math.min(min,d);if(d<1e-10)deg++;
 }
 assert.equal(deg,0);
 const ph=hash(p.array),cam=new T.OrthographicCamera(-1,1,1,-1,.01,50);
 for(let y=0;y<360;y+=5){let a=y*Math.PI/180;cam.position.set(5*Math.sin(a),0,5*Math.cos(a));cam.lookAt(0,0,0);cam.updateMatrixWorld();assert.equal(hash(p.array),ph)}
 const eyes=[];for(const o of root.children.filter(q=>q.name.endsWith('sclera'))){
  const p=o.geometry.attributes.position,ix=o.geometry.index.array,vs=Array.from({length:p.count},(_,i)=>[p.getX(i),p.getY(i),p.getZ(i)]),fs=Array.from({length:ix.length/3},(_,i)=>[ix[i*3],ix[i*3+1],ix[i*3+2]]),r=topologyReport({vertices:vs,faces:fs});
  assert(!r.nonManifold&&!r.misoriented&&r.components===1&&r.boundaryLoops.length===0);
  const h=hash(p.array);eyes.push({name:o.name,vertices:p.count,faces:fs.length,hash:h});
 }
 if(hist){if(name==='blink'){assert(ea.every((a,i)=>a.height<hist.ea[i].height*.55),'Blink aperture failed to shrink');assert(ea.every((a,i)=>Math.abs(a.width-hist.ea[i].width)<.006),'Blink moved physical eye corners');}if(name==='mouth')assert(ma.height>hist.ma.height*1.25,'Mouth aperture failed to open');assert.deepEqual(eyes,hist.eyes)}
 else hist={topology:t,ea,ma,eyes};
 console.log(name,{v:p.count,triangles:ix.length/3,topology:t,xyz:ph,minimumTriangleArea:min,eyeApertures:ea,mouthAperture:ma,eyes,restored:data.restored});
 if(process.argv[2]&&name==='neutral'){
  globalThis.self=globalThis;globalThis.FileReader=class{readAsArrayBuffer(b){b.arrayBuffer().then(x=>{this.result=x;this.onloadend?.()})}readAsDataURL(b){b.arrayBuffer().then(x=>{this.result='data:'+b.type+';base64,'+Buffer.from(x).toString('base64');this.onloadend?.()})}};
  bakePortableBackfaces(root);const scene=new T.Scene();scene.add(root);const glb=await new GLTFExporter().parseAsync(scene,{binary:true});
  const read=(await new GLTFLoader().parseAsync(glb,'')).scene;for(const target of root.children.filter(o=>o.name==='head'||o.name.endsWith('sclera')||o.name==='recessed oral cavity')){
    let match;read.traverse(o=>{if(o.name===target.name.replace(/ /g,'_')||o.name===target.name)match=o});assert(match);assert.deepEqual(match.geometry.attributes.position.array,target.geometry.attributes.position.array);assert.deepEqual(match.geometry.index.array,target.geometry.index.array)
  }
  await mkdir(process.argv[2],{recursive:true});await writeFile(join(process.argv[2],'semantic-head.glb'),Buffer.from(glb));console.log('actual GLB independently decoded',glb.byteLength)
 }
}
