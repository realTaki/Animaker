import * as T from 'three';
import {GLTFLoader} from 'three/examples/jsm/loaders/GLTFLoader.js';
const cfg=window.CFG,S=cfg.fineResolution;
const renderer=new T.WebGLRenderer({antialias:true,preserveDrawingBuffer:true,alpha:false});renderer.setPixelRatio(1);renderer.outputColorSpace=T.SRGBColorSpace;renderer.toneMapping=T.NoToneMapping;renderer.setSize(S,S,false);document.body.appendChild(renderer.domElement);
const gl=renderer.getContext();const scene=new T.Scene();scene.background=new T.Color(0xf7f4ee);scene.add(new T.HemisphereLight(0xffffff,0xa4a4b1,1.55));const light=new T.DirectionalLight(0xfff8ee,2);scene.add(light);scene.add(light.target);
const load=b=>new Promise((y,n)=>new GLTFLoader().parse(b,'',y,n));const pause=()=>new Promise(r=>setTimeout(r,0));
const hash=async a=>[...new Uint8Array(await crypto.subtle.digest('SHA-256',a.buffer))].map(v=>v.toString(16).padStart(2,'0')).join('');
async function encode(a){const b=new Uint8Array(await new Response(new Blob([a]).stream().pipeThrough(new CompressionStream('gzip'))).arrayBuffer());let q=[];for(let i=0;i<b.length;i+=16384)q.push(String.fromCharCode(...b.subarray(i,i+16384)));return {sha256:await hash(a),gzipBase64:btoa(q.join('')),uncompressedBytes:a.length}}
async function prepare(g){
  const parts=[],rest=new Map(),skeletons=new Set();
  g.scene.traverse(o=>{
    rest.set(o,[o.position.clone(),o.quaternion.clone(),o.scale.clone(),o.morphTargetInfluences?.slice()]);
    if(o.isMesh){const assoc=g.parser.associations.get(o);if(assoc?.nodes===undefined)throw Error('No exact source node association '+o.name);parts.push({id:assoc.nodes,name:o.name,m:o});
      // Both arms use no-cull actual source ordinary quality route; prior e4
      // demonstrated stale skinned bounds, not a new experimental variable.
      if(o.isSkinnedMesh){o.frustumCulled=false;skeletons.add(o.skeleton);}
    }
  });
  parts.sort((a,b)=>a.id-b.id);if(new Set(parts.map(p=>p.id)).size!==parts.length)throw Error('native primitive cardinality not qualified');
  const meta={actualNativeMeshCount:parts.length,actualNativeV:parts.reduce((a,z)=>a+z.m.geometry.attributes.position.count,0),actualNativeT:parts.reduce((a,z)=>a+z.m.geometry.index.count/3,0),actualUniqueLoadedSkeletons:skeletons.size,actualUniqueSkeletonBoneMatrixBytes:[...skeletons].reduce((a,z)=>a+z.boneMatrices.byteLength,0),actualLoadedBoneCounts:[...skeletons].map(s=>s.bones.length),actualUniqueSkeletonInverseMatrixObjects:[...skeletons].reduce((a,z)=>a+z.boneInverses.length,0),actualMorphMeshes:parts.filter(z=>z.m.morphTargetInfluences?.length).length,actualNativeNodes:parts.map(z=>[z.id,z.name,z.m.geometry.attributes.position.count,z.m.geometry.index.count/3,z.m.morphTargetInfluences?.length??0]),actualNativeIndexArrays:parts.map(z=>[z.id,z.m.geometry.index.array.constructor.name,z.m.geometry.index.count,z.m.geometry.index.array.byteLength]),actualNativeTotalIndexBytes:parts.reduce((v,z)=>v+z.m.geometry.index.array.byteLength,0),actualAnimationNames:g.animations.map(a=>a.name)};
  const inverseRows=[];
  for(const {id,m} of parts)if(m.isSkinnedMesh){
    const s=m.skeleton,bv=new Float32Array(s.boneInverses.length*16);
    for(let i=0;i<s.boneInverses.length;i++)bv.set(s.boneInverses[i].elements,i*16);
    inverseRows.push({node:id,jointCount:s.bones.length,orderedBoneNames:s.bones.map(x=>x.name),orderedNativeBoneNodeIDs:s.bones.map(x=>g.parser.associations.get(x)?.nodes??null),actualLoadedRawFloat32InverseBindSHA256:await hash(bv)});
  }
  meta.actualLoadedPerOwnerInverseBindRows=inverseRows;
  meta.actualLoadedIndexHashes=[];meta.actualOpaqueStockMaterials=true;meta.actualMaterialFlags=[];
  for(const {id,m}of parts){const a=m.geometry.index.array;meta.actualLoadedIndexHashes.push({nodeID:id,sha256:await hash(a.slice()),constructor:a.constructor.name,actualCount:a.length});
    const mt=Array.isArray(m.material)?m.material:[m.material];const vals=mt.map(z=>[z.transparent,z.depthWrite,z.alphaTest,z.opacity,z.side,z.depthFunc,z.depthTest]);
    meta.actualOpaqueStockMaterials&&=vals.every(z=>z[0]===false&&z[1]===true&&z[2]===0&&z[3]===1&&z[6]===true);meta.actualMaterialFlags.push({id,vals});}
  function apply(c){
    for(const[o,[p,q,s,m]]of rest){o.position.copy(p);o.quaternion.copy(q);o.scale.copy(s);if(m)o.morphTargetInfluences.splice(0,m.length,...m)}
    let mixer=null;
    if(c.clip){mixer=new T.AnimationMixer(g.scene);const an=g.animations.find(a=>a.name===c.clip);if(!an)throw Error('unknown actual native clip '+c.clip);mixer.clipAction(an).setLoop(T.LoopOnce,1).play();mixer.setTime(c.time)}
    let explicit=0;for(const [name,w]of Object.entries(c.morphs??{}))for(const {m}of parts){const j=m.morphTargetDictionary?.[name];if(j!==undefined){m.morphTargetInfluences[j]=w;explicit++}}
    if(Object.keys(c.morphs??{}).length&&!explicit)throw Error('actual authored target absent');
    scene.updateMatrixWorld(true);for(const sk of skeletons)sk.update();
    let target;if(c.target){target=new T.Vector3(...c.target)}else{const a0=g.scene.getObjectByName(c.anchor);if(!a0)throw Error('no actual camera anchor');target=a0.getWorldPosition(new T.Vector3()).add(new T.Vector3(...c.offset))}
    const z=c.yaw*Math.PI/180,pi=c.pitch*Math.PI/180,d=new T.Vector3(Math.sin(z)*Math.cos(pi),Math.sin(pi),Math.cos(z)*Math.cos(pi)),right=new T.Vector3(Math.cos(z),0,-Math.sin(z)),u=new T.Vector3().crossVectors(d,right),s=c.span/2,cam=new T.OrthographicCamera(-s,s,s,-s,.001,20);
    cam.up.copy(u);cam.position.copy(target).addScaledVector(d,3);cam.lookAt(target);cam.updateMatrixWorld(true);light.position.copy(target).add(new T.Vector3(-.8,1.5,2));light.target.position.copy(target);light.target.updateMatrixWorld(true);
    return {cam,mixer,target:target.toArray(),active:parts.filter(z=>z.m.morphTargetInfluences?.some(x=>x!==0)).length,explicit};
  }
  async function poseData(){const a=new Float32Array(meta.actualNativeV*3);let j=0;const v=new T.Vector3();for(const {m}of parts)for(let i=0;i<m.geometry.attributes.position.count;i++){m.getVertexPosition(i,v);v.applyMatrix4(m.matrixWorld);if(!Number.isFinite(v.x+v.y+v.z))throw Error('nonfinite actual native');a[j++]=v.x;a[j++]=v.y;a[j++]=v.z}
   if(j!==a.length)throw Error('native V mismatch');return encode(new Uint8Array(a.buffer))}
  return {meta,apply,poseData};
}
function remove(g){scene.remove(g.scene);const ge=new Set(),ma=new Set(),te=new Set(),sk=new Set();g.scene.traverse(o=>{if(o.geometry)ge.add(o.geometry);if(o.material)for(const x of(Array.isArray(o.material)?o.material:[o.material]))ma.add(x);if(o.isSkinnedMesh)sk.add(o.skeleton)});for(const m of ma)for(const v of Object.values(m))if(v?.isTexture)te.add(v);for(const t of te)t.dispose();for(const m of ma)m.dispose();for(const gg of ge)gg.dispose();for(const s of sk)s.dispose();}
function bytes(key){return Uint8Array.from(atob(cfg.assets[key]),c=>c.charCodeAt(0)).buffer}
async function oneParse(key){const b=bytes(key),t=performance.now();const g=await load(b);const parseMs=performance.now()-t;return {g,parseMs}}
(async()=>{
 window.FRAME_DATA=[];const roles={},records=[],timings=[];
 for(const key of cfg.qualityOrder){const [role,arm]=key.split('-');const {g,parseMs}=await oneParse(key);scene.add(g.scene);scene.updateMatrixWorld(true);const z=await prepare(g);roles[key]={...z.meta,actualQualityParseMilliseconds:parseMs};
  for(const c of cfg.cases.filter(x=>x.role===role)){
   const a=z.apply(c);const t0=performance.now();renderer.render(scene,a.cam);gl.finish();const renderMs=performance.now()-t0;const raw=new Uint8Array(S*S*4);gl.readPixels(0,0,S,S,gl.RGBA,gl.UNSIGNED_BYTE,raw);const frame=await encode(raw),p=await z.poseData();const id=key+'-'+c.id;
   records.push({id,role,arm,sourceCase:c,actualCameraTarget:a.target,actualActiveMorphMeshes:a.active,actualExplicitMorphRowsApplied:a.explicit,actualRenderMilliseconds:renderMs,actualPoseWorldFloat32SHA256:p.sha256,actualGBufferHashes:{color:frame.sha256,world:p.sha256},actualRenderDrawCalls:renderer.info.render.calls,actualRenderDrawTriangles:renderer.info.render.triangles,actualRendererMemoryGeometries:renderer.info.memory.geometries,actualRendererMemoryTextures:renderer.info.memory.textures});
   window.FRAME_DATA.push({id,frames:{color:frame,world:p}});a.mixer?.stopAllAction();window.PROGRESS=id;await pause();
  }
  remove(g);await pause();
 }

 window.RECEIPT={backend:'Three r'+T.REVISION+' ordinary GLTFLoader native WebGLRenderer, fixed no-cull skins',roles,records,parseTimings:timings};document.title='READY'
})().catch(e=>{window.RECEIPT={error:String(e),stack:e.stack,progress:window.PROGRESS};document.title='FAILED';console.error(e)})
