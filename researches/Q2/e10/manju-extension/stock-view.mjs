import * as T from 'three';import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js';
(async()=>{try{
const obs=JSON.parse(document.querySelector('#camera-roster').textContent);
const roster=JSON.parse(document.querySelector('#payload-roster').textContent);
const W=310,H=360,S=264,F=[0,42,210,86,176],R=6;
const scene=new T.Scene();scene.background=new T.Color('#ede8e2');scene.add(new T.HemisphereLight(0xfff8ee,0xb2a9a7,1.3));
const key=new T.DirectionalLight(0xfff6e4,1.7);key.position.set(2,3,4);scene.add(key);
const fill=new T.DirectionalLight(0xdde6ff,.9);fill.position.set(-4,2,1);scene.add(fill);
const roots=[],parts=[],mats=[],sha=[];
for(const item of roster){
 const bytes=Uint8Array.from(atob(document.querySelector('#'+item.id).textContent.trim()),c=>c.charCodeAt(0));
 const actual=[...new Uint8Array(await crypto.subtle.digest('SHA-256',bytes))].map(x=>x.toString(16).padStart(2,'0')).join('');
 if(actual!==item.sha)throw Error('GLB SHA mismatch '+item.id);
 const gltf=await new GLTFLoader().parseAsync(bytes.buffer,'');roots.push(gltf.scene);scene.add(gltf.scene);
 const p=[];gltf.scene.traverse(x=>{if(x.isMesh)p.push(x)});if(p.length!==4)throw Error('primitive mismatch');parts.push(p);mats.push(p.map(x=>x.material));sha.push(actual);
}
const r=new T.WebGLRenderer({antialias:true,alpha:false,preserveDrawingBuffer:true});r.setPixelRatio(1);r.setSize(W*F.length,H*R,false);r.outputColorSpace=T.SRGBColorSpace;r.setScissorTest(true);document.body.style.margin='0';document.body.append(r.domElement);
const cam=new T.OrthographicCamera(-W/S/2,W/S/2,H/S/2,-H/S/2,.1,20),clay=new T.MeshStandardMaterial({color:0xd4c9bb,roughness:.88,side:T.FrontSide});
for(let row=0;row<R;row++){
 const k=row%3;roots.forEach((x,i)=>x.visible=k===i);for(let i=0;i<parts[k].length;i++)parts[k][i].material=row>=3?clay:mats[k][i];
 for(let j=0;j<F.length;j++){const o=obs[F[j]],a=T.MathUtils.degToRad(o.yaw),right=new T.Vector3(Math.cos(a),0,-Math.sin(a)),at=new T.Vector3(0,o.centerY,0).addScaledVector(right,(W/2-o.centerX)/S);cam.position.copy(at).add(new T.Vector3(Math.sin(a)*4,0,Math.cos(a)*4));cam.lookAt(at);cam.updateProjectionMatrix();r.setViewport(j*W,(R-row-1)*H,W,H);r.setScissor(j*W,(R-row-1)*H,W,H);r.render(scene,cam);}
}
window.receipt={sha:sha[2],allPayloadSha256:sha,frames:F,scope:'Actual ordinary GLTFLoader original and bounded local Manju anterior mesh arms, first3 standard fixed original pigment, lower3 clay, same source cameras, no posterior/ears/neck/rig; no artist acceptance',triangles:parts.map(ps=>ps.reduce((n,x)=>n+x.geometry.index.count/3,0)),width:W*F.length,height:H*R};
window.capture=()=>r.domElement.toDataURL('image/png');document.title='READY';
}catch(e){window.captureError=String(e.stack||e);document.title='ERROR'}})();
