import * as T from 'three';import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js';
const cfg=JSON.parse(document.querySelector('#cfg').textContent), cams=JSON.parse(document.querySelector('#cams').textContent),loader=new GLTFLoader();
const hex=ab=>Array.from(new Uint8Array(ab),b=>b.toString(16).padStart(2,'0')).join('');
async function hash(x){if(typeof x==='string')x=new TextEncoder().encode(x);else if(Array.isArray(x))x=new Float64Array(x);return hex(await crypto.subtle.digest('SHA-256',x));}
async function attr(a){if(!a)return null;return [a.count,a.itemSize,a.normalized,await hash(a.isInterleavedBufferAttribute?Array.from({length:a.count},(_,i)=>Array.from({length:a.itemSize},(_,j)=>a.getComponent(i,j))).flat():a.array)]}
async function receipt(g){
 g.scene.updateMatrixWorld(true);const rows=[];
 g.scene.traverse(o=>{if(o.isMesh)rows.push(o);});
 const out=[];
 for(const m of rows){const g=m.geometry,ms=Array.isArray(m.material)?m.material:[m.material];
  const at={};for(const k of Object.keys(g.attributes).sort())at[k]=await attr(g.attributes[k]);const morph={};for(const k of Object.keys(g.morphAttributes).sort())morph[k]=await Promise.all(g.morphAttributes[k].map(attr));
  const materials=ms.map(m=>[m.name,m.type,m.color?.toArray(),m.opacity,m.transparent,m.side,m.roughness,m.metalness,m.emissive?.toArray(),m.map?[m.map.image?.width,m.map.image?.height,m.map.colorSpace,m.map.flipY]:null]);
  out.push({name:m.name,world:m.matrixWorld.elements,attributes:at,index:await attr(g.index),morph,relative:g.morphTargetsRelative,morphDictionary:m.morphTargetDictionary,morphInfluence:m.morphTargetInfluences,materials,
   skin:m.isSkinnedMesh?{boneNames:m.skeleton.bones.map(b=>b.name),inverseHash:await hash(m.skeleton.boneInverses.flatMap(x=>x.elements)),bindHash:await hash(m.bindMatrix.elements),bindInverseHash:await hash(m.bindMatrixInverse.elements)}:null});
 }
 const animations=[];for(const a of g.animations){const tracks=[];for(const t of a.tracks)tracks.push([t.name,t.getInterpolation(),await hash(t.times),await hash(t.values)]);animations.push({name:a.name,duration:a.duration,tracks})}
 return {meshes:out,animations};
}
async function load(id){const b=Uint8Array.from(atob(document.querySelector('#'+id).textContent.trim()),s=>s.charCodeAt(0));const g=await loader.parseAsync(b.buffer,'');return [g,await hash(b),await receipt(g)]}
let scene,renderer,groups,materials,camera;
function draw(){
 const W=cfg.camera.width,H=cfg.camera.height,N=cams.length;const clay=new T.MeshStandardMaterial({color:'#'+cfg.clayHex,roughness:.88,metalness:0,side:T.FrontSide});const red=new T.MeshBasicMaterial({color:0xff0000,side:T.FrontSide});
 for(let r=0;r<4;r++){const gi=r===3?1:0;groups.forEach((g,i)=>g.visible=i===gi);scene.background=new T.Color(r===2?0x000000:0xd2d2d0);
  const meshes=[];groups[gi].traverse(o=>{if(o.isMesh)meshes.push(o)});meshes.forEach((m,i)=>m.material=r===1?clay:r===2?red:materials[gi][i]);
  for(let i=0;i<N;i++){const q=cams[i];camera.fov=q.fov;camera.position.fromArray(q.eye);camera.lookAt(new T.Vector3().fromArray(q.target));camera.updateMatrixWorld(true);camera.updateProjectionMatrix();renderer.setViewport(i*W,(3-r)*H,W,H);renderer.setScissor(i*W,(3-r)*H,W,H);renderer.render(scene,camera)}
 }
}
(async()=>{let t=performance.now();const [a,ah,ar]=await load('old'),[b,bh,br]=await load('new');window.receipt={sourceHash:ah,outputHash:bh,source:ar,output:br,loadMs:performance.now()-t,three:T.REVISION};
 if(document.body.dataset.rig==='yes'){document.title='READY';return;}
 const W=cfg.camera.width,H=cfg.camera.height,N=cams.length;
 renderer=new T.WebGLRenderer({antialias:true,alpha:false,preserveDrawingBuffer:true});renderer.setPixelRatio(1);renderer.setSize(W*N,H*4,false);renderer.outputColorSpace=T.SRGBColorSpace;renderer.toneMapping=T.NoToneMapping;document.body.appendChild(renderer.domElement);renderer.setScissorTest(true);
 scene=new T.Scene();scene.add(new T.HemisphereLight(...cfg.lights.hemi));for(const name of ['key','fill']){const x=cfg.lights[name],l=new T.DirectionalLight(x[0],x[1]);l.position.set(...x.slice(2));scene.add(l)}
 groups=[a.scene,b.scene];materials=[];for(const g of groups){scene.add(g);const ms=[];g.traverse(o=>{if(o.isMesh)ms.push(o.material)});materials.push(ms);}
 camera=new T.PerspectiveCamera(cams[0].fov,W/H,.1,1000);t=performance.now();draw();window.receipt.drawSubmitMs=performance.now()-t;window.redraw=draw;document.title='READY';
})().catch(e=>{document.title='ERROR';document.body.textContent=String(e);console.error(e)});
