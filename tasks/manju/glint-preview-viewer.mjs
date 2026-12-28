// Experimental preview on the actual ordinary frozen asset. No role model
// generator is imported; only new fixed attached pigment meshes are added.
// Geometry and COLOR_0 receipts are independently checked before pixels.
import * as T from 'three';import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js';import {geometryReceipt} from '../../base/qa/geometry-receipt.mjs';import {makeContinuousCrownGlint} from './continuous-glint.mjs';import guides from './layered-hair-guides.json' with {type:'json'};
const renderer=new T.WebGLRenderer({canvas:document.querySelector('canvas'),antialias:true,preserveDrawingBuffer:true}),scene=new T.Scene();scene.background=new T.Color('#ede8e2');scene.add(new T.AmbientLight(0xfffaf9,1.79));const sun=new T.DirectionalLight(0xfff4ec,1.55);sun.position.set(-2,4,4);scene.add(sun);const cam=new T.OrthographicCamera(-1,1,1,-1,.02,50),stage=new T.Group();scene.add(stage);const deg=x=>x*Math.PI/180;let root,hair,old=[],fresh=[];
const named=(i,n)=>'hair_'+String(i).padStart(2,'0')+'_'+n.replace(/[^A-Za-z0-9_]/g,'_');
async function load(b64,final=false){
 const bytes=Uint8Array.from(atob(b64),c=>c.charCodeAt(0)),g=await new GLTFLoader().parseAsync(bytes.buffer,'');root=g.scene.children[0];if(!root)throw Error('Missing actual source model root');stage.add(root);root.position.y=-.5;
 const shades=[0x746578,0x7b6c7e,0x736579].map(x=>new T.Color(x));const same=(a,b)=>Math.abs(a.r-b.r)+Math.abs(a.g-b.g)+Math.abs(a.b-b.b)<1e-6;
 root.traverse(o=>{if(/explicit.*layered.*hair/i.test(o.name)&&!o.isMesh&&o.children.length)hair=o;if(o.isMesh&&o.name.startsWith('hair_detail_')&&!o.geometry.attributes.color&&shades.some(c=>same(o.material.color,c)))old.push(o);});
 if(!hair||old.length!==(final?0:40))throw Error('Unexpected legacy pigment inventory: '+old.length);
 const decorated=[];if(final)root.traverse(o=>{if(o.isMesh&&o.name.startsWith('hair_detail_')&&o.geometry.attributes.color&&o.geometry.index)decorated.push(o)});const equal=(a,b)=>a.length===b.length&&a.every((x,i)=>x===b[i]);
 const physical=[{name:'HEAD',mesh:root.getObjectByName('semantic_063_head')},{name:'closed scalp root cap',mesh:root.getObjectByName('hair_00_closed_scalp_root_cap')}];
 for(const [j,q]of guides.ribbons.entries()){
  const i=j+1,name=named(i,q.name),p=root.getObjectByName(name);if(!p)throw Error('Missing actual parent '+name);physical.push({name:q.name,mesh:p});const m=makeContinuousCrownGlint(q,p,j,globalThis.STUDY_GLINT_STYLE||'smooth');if(!m)continue;if(final){const a=m.geometry,match=decorated.filter(o=>{const g=o.geometry;return equal(g.attributes.position.array,a.attributes.position.array)&&equal(g.index.array,a.index.array)&&equal(g.attributes.color.array,a.attributes.color.array)});if(match.length!==1)throw Error('Missing unique actual exported pigment '+q.name);fresh.push({name:q.name,mesh:match[0]});}else{m.position.copy(p.position);m.quaternion.copy(p.quaternion);m.scale.copy(p.scale);p.parent.add(m);fresh.push({name:q.name,mesh:m});}
 }
 if(fresh.length!==40||physical.length!==74)throw Error('Unexpected actual decoration/physical inventory');const pack=o=>({name:o.name,positions:o.mesh.geometry.attributes.position.array,indices:o.mesh.geometry.index.array});
 const phys=await geometryReceipt(physical.map(pack)),pigment=await geometryReceipt(fresh.map(pack));const length=fresh.reduce((n,o)=>n+o.mesh.geometry.attributes.color.array.length,0),color=new ArrayBuffer(length*4),dv=new DataView(color);let at=0;for(const o of fresh)for(const x of o.mesh.geometry.attributes.color.array){dv.setFloat32(at,x,true);at+=4;}const sha=Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',color)),n=>n.toString(16).padStart(2,'0')).join('');
 return{physical:phys,pigment,colors:{sha256:sha,bytes:color.byteLength},old:old.length,new:fresh.length,final,opaque: fresh.every(o=>!o.mesh.material.transparent&&o.mesh.material.opacity===1&&o.mesh.material.vertexColors)};
}
function pose(roll,pitch,scale){
 const q=new T.Quaternion().setFromAxisAngle(new T.Vector3(0,0,1),deg(roll)).multiply(new T.Quaternion().setFromAxisAngle(new T.Vector3(1,0,0),deg(pitch))),pivot=new T.Vector3(0,.5,0),m=new T.Matrix4().makeTranslation(0,.5,0).multiply(new T.Matrix4().makeRotationFromQuaternion(q)).multiply(new T.Matrix4().makeTranslation(0,-.5,0));
 for(const o of root.children){if(o===hair||o.userData.region==='face-anchor'){o.updateMatrix();o.matrixAutoUpdate=false;o.matrix.premultiply(m);}else if(o.userData.region==='head-neck'){
  const a=o.geometry.attributes.position;for(let i=0;i<a.count;i++){const p=new T.Vector3().fromBufferAttribute(a,i),z=p.clone().sub(pivot).applyQuaternion(q).add(pivot);let t=Math.max(0,Math.min(1,(p.y+.34)/.36));t=t*t*(3-2*t);p.lerp(z,t);a.setXYZ(i,p.x,p.y,p.z)}a.needsUpdate=true;o.geometry.computeVertexNormals();o.geometry.computeBoundingSphere();
 }}stage.scale.setScalar(scale);
}
function draw(mode,yaw,dx,dy,size=520,span=1.65){for(const o of old)o.visible=mode==='old';for(const o of fresh)o.mesh.visible=mode==='new';const a=deg(yaw),right=new T.Vector3(Math.cos(a),0,-Math.sin(a)),at=right.multiplyScalar(-dx).add(new T.Vector3(0,-dy,0));cam.position.set(5*Math.sin(a),0,5*Math.cos(a)).add(at);cam.lookAt(at);cam.left=-span/2;cam.right=span/2;cam.top=span/2;cam.bottom=-span/2;cam.updateProjectionMatrix();renderer.setSize(size,size,false);renderer.render(scene,cam);return renderer.domElement.toDataURL('image/png');}
window.glintStudy={load,pose,draw};
