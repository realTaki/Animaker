import * as T from 'three';import {GLTFLoader} from 'three/examples/jsm/loaders/GLTFLoader.js';
const cfg=window.CFG,raw=Uint8Array.from(atob(cfg.native),c=>c.charCodeAt(0)).buffer;
const l=new GLTFLoader(),load=()=>new Promise((a,j)=>l.parse(raw.slice(0),'',a,j));
const size=cfg.camera.resolution,center=new T.Vector3(...cfg.camera.center),D=3,SC=cfg.camera.span_m/size,fo=D/SC;
const renderers=[false,true].map(id=>{let r=new T.WebGLRenderer({antialias:!id,preserveDrawingBuffer:true});r.setSize(size,size);r.setPixelRatio(1);r.outputColorSpace=T.SRGBColorSpace;r.toneMapping=T.NoToneMapping;r.setClearColor(id?0x000000:0xeceff3,1);return r});
document.body.appendChild(renderers[0].domElement);
const c=new T.PerspectiveCamera(2*Math.atan(size/(2*fo))*180/Math.PI,1,.01,20);
const sha=async a=>Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',a.buffer)),x=>x.toString(16).padStart(2,'0')).join('');
function idmat(old,white){const m=new T.MeshBasicMaterial({map:old.map||null,color:white?0xffffff:0x000000,side:old.side,alphaTest:old.alphaTest||.01,transparent:false,depthWrite:true,depthTest:true});m.onBeforeCompile=sh=>{sh.fragmentShader=sh.fragmentShader.replace('#include <map_fragment>','#include <map_fragment>\n diffuseColor.rgb=vec3('+(white?'1.0':'0.0')+');')};m.customProgramCacheKey=()=>white?'mask-white':'mask-black';return m}
window.READY=null;
(async()=>{const rgb=await load(),id=await load();let orig=null;id.scene.traverse(o=>{if(o.isMesh){const z=id.parser.associations.get(o);if(z?.meshes===cfg.faceMap.mesh&&z?.primitives===cfg.faceMap.primitive)orig=o}});if(!orig)throw Error('native target association missing');
const ix=orig.geometry.index.array,rawU=new Uint32Array(ix);let hash=await sha(rawU);if(hash!==cfg.faceMap.uint_index_sha)throw Error('index hash mismatch '+hash);
const faceIDs=new Set(cfg.faceMap.face_indices),picked=[],rest=[];for(let t=0;t<ix.length/3;t++)(faceIDs.has(t)?picked:rest).push(ix[3*t],ix[3*t+1],ix[3*t+2]);if(picked.length!==580*3)throw Error('native target triangle count');
let target=orig.clone();target.geometry=orig.geometry.clone();target.geometry.setIndex(picked);target.material=orig.material;target.name='actual-target-owner';orig.geometry=orig.geometry.clone();orig.geometry.setIndex(rest);orig.parent.add(target); const sourceMaterial=target.material;
id.scene.traverse(o=>{if(o.isMesh){o.visible=(o===target);if(Array.isArray(o.material))throw Error('unexpected material array');o.material=idmat(o.material,o===target)}});
let sc=new T.Scene(),si=new T.Scene();sc.add(rgb.scene);si.add(id.scene);let he=new T.HemisphereLight(0xffffff,0xd4d7df,2.3);sc.add(he);let li=new T.DirectionalLight(0xffffff,1.4);li.position.copy(center).add(new T.Vector3(-1,2,2));sc.add(li);si.add(he.clone());si.add(li.clone());const ownerMaterial=target.material;
window.READY={index_sha:hash,sourceTriangleCount:ix.length/3,targetTriangles:picked.length/3,renderResolution:size,perspectiveDistance:D,meterPerPixelAtCenter:SC,sourceConsumption:'stock GLTFLoader actual original native member only, original P/I/UV/baseColor/skin, isolated in actual rest scene. VRM custom MToon shader not implemented.',oracleId:'artist-isolated native face subset; original alpha maps and depth test against same actual component only'};
window.capture=k=>{let a=2*Math.PI*k/192,n=new T.Vector3(Math.sin(a),0,Math.cos(a));c.position.copy(center).addScaledVector(n,D);c.up.set(0,1,0);c.lookAt(center);let out=[];for(let i=0;i<2;i++){target.material=i?ownerMaterial:sourceMaterial;renderers[i].render(si,c);out.push(renderers[i].domElement.toDataURL('image/png').split(',')[1])}return out};document.title='READY';
})().catch(e=>{document.title='FAILED';window.ERROR=e.stack;console.error(e)});
