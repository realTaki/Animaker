import assert from 'node:assert/strict';
import {spawnSync} from 'node:child_process';
import {Group,MeshBasicMaterial,Vector3} from 'three';
import {GLTFExporter} from 'three/addons/exporters/GLTFExporter.js';
import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js';
import {strand} from '../../base/neutral-study/surfaces.mjs';
import {legacyStrandFrames} from '../../base/neutral-study/swept-ribbon.mjs';
const V=x=>new Vector3(...x),material=new MeshBasicMaterial({color:0x6082c5}),profile=[[0,.004],[.5,.006],[1,.003]],tip=[[0,.004],[.5,.006],[1,0]],both=[[0,0],[.5,.006],[1,0]];
const line=axis=>[0,.03,.06,.09].map(s=>axis.map(x=>x*s));
const bend=[[-.045,-.014,0],[-.023,-.002,0],[.015,0,0],[.045,.011,.004]];
const cases=[['X old regression',line([1,0,0]),profile,561,1024],['negative X',line([-1,0,0]),profile,561,1024],['Y true tip',line([0,1,0]),tip,545,1008],['both end tips',line([0,0,1]),both,529,992],['smooth guide crosses global-X',bend,tip,545,1008],['two endpoints',[[0,0,0],[0,.12,0]],profile,561,1024]];
const pool=new Group(),fixtures=[];
function inspect(g,v,t){
 const P=g.getAttribute('position'),N=g.getAttribute('normal'),U=g.getAttribute('uv'),I=g.index.array;assert.equal(P.count,v);assert.equal(I.length/3,t);assert.equal(U.count,v);assert(Array.from(P.array).every(Number.isFinite));assert(Array.from(N.array).every(Number.isFinite));
 const vertices=Array.from({length:v},(_,i)=>[P.getX(i),P.getY(i),P.getZ(i)]);let min=Infinity;
 for(let j=0;j<I.length;j+=3){const a=V(vertices[I[j]]),b=V(vertices[I[j+1]]),c=V(vertices[I[j+2]]),area=b.sub(a).cross(c.sub(a)).length()*.5;assert(area>0);min=Math.min(min,area);}
 for(let i=0;i<v;i++)assert(Math.abs(new Vector3().fromBufferAttribute(N,i).length()-1)<1e-5);
 return {vertices,indices:Array.from(I),min};
}
for(const [name,path,width,v,t]of cases){
 const m=strand(name,{path,width,thickness:.4},material);assert.equal(m.name,name);assert.equal(m.material,material);const g=m.geometry,d=inspect(g,v,t);pool.add(m);fixtures.push({name,...d});
 const endCount=p=>d.vertices.filter(x=>x.every((z,i)=>z===Math.fround(p[i]))).length;
 if(width[0][1]===0){assert.equal(endCount(path[0]),1);assert.equal(d.indices.filter(i=>i===0).length,16);}
 if(width.at(-1)[1]===0){assert.equal(endCount(path.at(-1)),1);assert.equal(d.indices.filter(i=>i===d.vertices.length-1).length,16);}
 // Positive rings keep the exact split UV seam and a common finite normal.
 const offset=width[0][1]===0?1:0,count=(width[0][1]===0?32:33)-(width.at(-1)[1]===0?1:0),n=g.getAttribute('normal'),u=g.getAttribute('uv');
 for(let j=0;j<count;j++){const a=offset+j*17,b=a+16;assert.deepEqual(d.vertices[a],d.vertices[b]);assert.deepEqual([n.getX(a),n.getY(a),n.getZ(a)],[n.getX(b),n.getY(b),n.getZ(b)]);assert.equal(u.getX(a),0);assert.equal(u.getX(b),1);assert.equal(u.getY(a),u.getY(b));}
 const {sections}=legacyStrandFrames(path,32);for(let i=0;i<sections.length;i++){const s=sections[i];assert(Math.abs(s.tangent.dot(s.side))<1e-9);if(i)assert(s.side.dot(sections[i-1].side)>.6);}
 console.log(name,`${v} vertices, ${t} triangles, minimum real area ${d.min}`);
}
const baseline={path:line([1,0,0]),width:profile,thickness:.4};
for(const bad of [
 {path:[[0,0,0],[0,0,0]]},{path:[[0,0,0],[.02,0,0],[.02,0,0],[.09,0,0]]},
 {path:[[0,0,0],[.02,.01,0],[0,0,0],[.09,0,0]]},{path:[[0,0,0],[.03,0,0],[.001,0,0],[.07,0,0]]},
 {path:[[0,0,0],[.03,,0],[.07,0,0]]},{path:[[0,0,0],,[.07,0,0]]},{path:[[0,0,0],[Infinity,0,0]]},
 {path:[[1e9,0,0],[1e9,.03,0],[1e9,.06,0]]},
 {width:[[0,0],[1,0]]},{width:[[0,.004],[.5,0],[1,.004]]},{width:[[0,.004],[.5,.002],[.5,.003],[1,0]]},
 {width:[[0,.004],[1,-.001]]},{width:[[0,.004],[1,NaN]]},{width:[[0,.004],,[1,0]]},{width:[[.1,.004],[1,0]]},
 {thickness:-.1},{thickness:Infinity}])assert.throws(()=>strand('invalid',{...baseline,...bad},material));
class FR{result;onloadend;readAsArrayBuffer(b){b.arrayBuffer().then(r=>{this.result=r;this.onloadend?.()})}}globalThis.FileReader=FR;if(!globalThis.ProgressEvent)globalThis.ProgressEvent=class{constructor(type,props){this.type=type;Object.assign(this,props)}};
const binary=await new GLTFExporter().parseAsync(pool,{binary:true});const ordinary=await new GLTFLoader().parseAsync(binary,'');const meshes=[];ordinary.scene.traverse(m=>{if(m.isMesh)meshes.push(m)});assert.equal(meshes.length,cases.length);
for(let i=0;i<meshes.length;i++){const m=meshes[i],d=inspect(m.geometry,cases[i][3],cases[i][4]);assert.deepEqual(d.vertices,fixtures[i].vertices);assert.deepEqual(d.indices,fixtures[i].indices);}
const exact=spawnSync('python',['-B','-c',`import sys,json,numpy as np\nfrom base.qa.strict_crossing_gate import exact\nrows=json.load(sys.stdin)\nfor q in rows:\n p=np.asarray(q['vertices'],float);f=np.asarray(q['indices'],int).reshape(-1,3);n=len(exact(p,f,np.ones(len(f),bool)))\n assert n==0,(q['name'],n)\n print(q['name'],'strict self',n)`],{input:JSON.stringify(fixtures),encoding:'utf8'});assert.equal(exact.status,0,exact.stdout+'\n'+exact.stderr);console.log(exact.stdout.trim());console.log('Legacy strand: actual GLB roundtrip, all real facets nondegenerate, explicit apex, 17 invalid guides/profiles rejected.');
