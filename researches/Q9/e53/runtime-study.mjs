import * as T from 'three';
import {GLTFLoader} from 'three/examples/jsm/loaders/GLTFLoader.js';
import {mergeGeometries} from 'three/examples/jsm/utils/BufferGeometryUtils.js';
const cfg=window.CFG;
const stable=x=>Array.isArray(x)?x.map(stable):(x&&typeof x==='object'?Object.fromEntries(Object.keys(x).sort().map(k=>[k,stable(x[k])])):x);
const key=x=>JSON.stringify(stable(x)),equal=(a,b)=>key(a)===key(b),matkey=m=>{let j=m.toJSON();delete j.uuid;delete j.name;delete j.metadata;return key(j)};
const hash=async a=>[...new Uint8Array(await crypto.subtle.digest('SHA-256',a.buffer))].map(v=>v.toString(16).padStart(2,'0')).join('');
const load=b=>new Promise((y,n)=>new GLTFLoader().parse(Uint8Array.from(atob(b),v=>v.charCodeAt(0)).buffer,'',y,n));
function attrs(g){return Object.fromEntries(Object.entries(g.attributes).map(([k,a])=>[k,[a.array?.constructor?.name,a.itemSize,a.normalized===true,a.isInterleavedBufferAttribute===true,a.gpuType,a.usage]]))}
function runtimeMaterial(m){return {key:matkey(m),flags:[m.type,m.side,m.transparent,m.opacity,m.alphaTest,m.depthWrite,m.depthTest,m.blending,m.colorWrite,m.polygonOffset,m.polygonOffsetFactor,m.polygonOffsetUnits,m.wireframe,m.forceSinglePass,m.vertexColors,m.toneMapped,m.alphaHash,m.visible]}}
function sameMat(a,b){if(!equal(runtimeMaterial(a),runtimeMaterial(b)))return false;for(const k of Object.keys(a)){if(a[k]?.isTexture && a[k]!==b[k])return false;}return true}
function meshes(g){const result=[];g.scene.traverse(o=>{if(o.isMesh){const n=g.parser.associations.get(o)?.nodes;if(n===undefined)throw Error('no actual owner association');result.push({n,o})}});result.sort((a,b)=>a.n-b.n);if(new Set(result.map(x=>x.n)).size!==result.length)throw Error('not unique owner');return result}
function structuralRuntimeCompat(a,b){let x=a.o,y=b.o,s=x.skeleton,t=y.skeleton;
 return {
  sameParent:x.parent===y.parent,
  sameLocalAndWorldTransform:equal(x.matrix.toArray(),y.matrix.toArray())&&equal(x.matrixWorld.toArray(),y.matrixWorld.toArray()),
  exactSkinBindModeMatrix:!!s&&!!t&&x.bindMode===y.bindMode&&equal(x.bindMatrix.toArray(),y.bindMatrix.toArray())&&equal(x.bindMatrixInverse.toArray(),y.bindMatrixInverse.toArray()),
  sameActualBoneObjectDomain:!!s&&!!t&&s.bones.length===t.bones.length&&s.bones.every((bone,i)=>bone===t.bones[i])&&equal(s.boneInverses.map(x=>x.toArray()),t.boneInverses.map(x=>x.toArray())),
  exactSourceAttributeLayout:equal(attrs(x.geometry),attrs(y.geometry))&&Object.values(x.geometry.attributes).every(z=>!z.isInterleavedBufferAttribute)&&Object.values(y.geometry.attributes).every(z=>!z.isInterleavedBufferAttribute),
  exactOpaqueStockMaterial:sameMat(x.material,y.material)&&!x.material.transparent&&x.material.alphaTest===0&&x.material.opacity===1,
  noMorphOrChildRenderOrGroups:!Object.keys(x.geometry.morphAttributes).length&&!Object.keys(y.geometry.morphAttributes).length&&!x.morphTargetInfluences?.length&&!y.morphTargetInfluences?.length&&!x.children.length&&!y.children.length&&x.geometry.groups.length===0&&y.geometry.groups.length===0,
  exactRenderFlags:equal([x.layers.mask,x.renderOrder,x.visible,x.castShadow,x.receiveShadow,x.frustumCulled,x.geometry.drawRange.start,String(x.geometry.drawRange.count)],[y.layers.mask,y.renderOrder,y.visible,y.castShadow,y.receiveShadow,y.frustumCulled,y.geometry.drawRange.start,String(y.geometry.drawRange.count)])&&x.geometry.drawRange.start===0&&x.geometry.drawRange.count===Infinity&&x.visible===true&&y.visible===true
 }
}
const pause=()=>new Promise(r=>setTimeout(r,0));
async function encode(a){const b=new Uint8Array(await new Response(new Blob([a]).stream().pipeThrough(new CompressionStream('gzip'))).arrayBuffer());let q=[];for(let i=0;i<b.length;i+=16384)q+=String.fromCharCode(...b.subarray(i,i+16384));return {sha256:await hash(a),gzipBase64:btoa(q),uncompressedBytes:a.length}}
function require(x,msg){if(!x)throw Error(msg)}
function ownArrays(g){return Object.fromEntries(Object.entries(g.attributes).map(([k,a])=>[k,a.array.byteLength]))}
function attributeBytes(g){return Object.values(g.attributes).reduce((n,a)=>n+a.array.byteLength,0)+g.index.array.byteLength}
function arrExact(a,b){if(a.length!==b.length||a.constructor!==b.constructor)return false;const x=new Uint8Array(a.buffer,a.byteOffset,a.byteLength),y=new Uint8Array(b.buffer,b.byteOffset,b.byteLength);for(let i=0;i<x.length;i++)if(x[i]!==y[i])return false;return true}
(async()=>{
 const g=await load(cfg.asset),scene=new T.Scene();scene.background=new T.Color(0xf7f4ee);scene.add(g.scene);scene.updateMatrixWorld(true);
 const originals=meshes(g),by=new Map(originals.map(x=>[x.n,x])),batches=[],mapped=new Map(),allSkins=new Set(),originalFlags=new Map(),originalParent=new Map(),rest=new Map(),rows=[];
 require(originals.length===cfg.sourceOwners,'source native owner count mismatch');
 g.scene.traverse(o=>{rest.set(o,[o.position.clone(),o.quaternion.clone(),o.scale.clone(),o.morphTargetInfluences?.slice()]);});
 for(const {n,o}of originals){originalFlags.set(n,{visible:o.visible,frustum:o.frustumCulled,material:o.material,geometry:o.geometry});originalParent.set(n,o.parent);if(o.isSkinnedMesh)allSkins.add(o.skeleton)}
 const sourceV=originals.reduce((s,z)=>s+z.o.geometry.attributes.position.count,0),sourceT=originals.reduce((s,z)=>s+z.o.geometry.index.count/3,0);
 require(sourceV===cfg.sourceV&&sourceT===cfg.sourceT,'source total shape mismatch');
 let buildMS=0,verifyMS=0,batchBytes=0,sourceBytes=originals.reduce((v,z)=>v+attributeBytes(z.o.geometry),0);
 for(const group of cfg.groups){
  const zz=group.sourceOwners.map(r=>by.get(r.node));require(zz.every(Boolean),'missing source owner');const first=zz[0],o=first.o;
  for(const x of zz)require(Object.values(structuralRuntimeCompat(first,x)).every(v=>v===true),'runtime source group not qualified '+group.groupID+':'+x.n);
  const t0=performance.now();const geom=mergeGeometries(zz.map(x=>x.o.geometry),false);require(geom!==null&&geom.groups.length===0,'merge failure');
  const mesh=new T.SkinnedMesh(geom,o.material);mesh.name='Q9e53_render_only_'+group.groupID;mesh.position.copy(o.position);mesh.quaternion.copy(o.quaternion);mesh.scale.copy(o.scale);mesh.matrixAutoUpdate=o.matrixAutoUpdate;mesh.matrix.copy(o.matrix);
  mesh.layers.mask=o.layers.mask;mesh.renderOrder=o.renderOrder;mesh.castShadow=o.castShadow;mesh.receiveShadow=o.receiveShadow;mesh.bindMode=o.bindMode;mesh.visible=false;mesh.frustumCulled=false;o.parent.add(mesh);scene.updateMatrixWorld(true);mesh.bind(o.skeleton,o.bindMatrix);scene.updateMatrixWorld(true);
  require(equal(mesh.matrixWorld.toArray(),o.matrixWorld.toArray())&&mesh.skeleton===o.skeleton&&equal(mesh.bindMatrix.toArray(),o.bindMatrix.toArray())&&equal(mesh.bindMatrixInverse.toArray(),o.bindMatrixInverse.toArray()),'batch bind/world mismatch');buildMS+=performance.now()-t0;
  const t1=performance.now();let vo=0,io=0;const owners=[];const gb=geom.attributes;for(const z of zz){
   const og=z.o.geometry;const v=og.attributes.position.count;const it=og.index.count;const ah={};
   for(const [k,a]of Object.entries(og.attributes)){const bb=gb[k];require(a.itemSize===bb.itemSize&&a.normalized===bb.normalized&&a.array.constructor===bb.array.constructor,'merged attr layout differs');const b=bb.array.slice(vo*a.itemSize,(vo+v)*a.itemSize);require(arrExact(a.array,b),'merged owner raw attributes changed '+z.n+' '+k);ah[k]=await hash(b);}
   const i=Uint32Array.from(og.index.array);const j=Uint32Array.from(geom.index.array.slice(io,io+it),v=>v-vo);require(arrExact(i,j),'merged owner actual index/face order mismatch');
   const ih=await hash(j),exp=group.sourceOwners.find(r=>r.node===z.n);require(ih===exp.actualOriginalNativeIndexU32Hash,'actual owner source triangle identity mismatch');
   require(!mapped.has(z.n),'duplicate grouped source owner');mapped.set(z.n,{mesh,vertexOffset:vo,indexStart:io,indexCount:it});
   owners.push({node:z.n,actualOriginalVertexCount:v,actualOriginalTriangleCount:it/3,actualCombinedVertexOffset:vo,actualCombinedIndexOffset:io,actualCombinedIndexCount:it,actualOriginalNumericIndexU32SHA256:ih,actualAllOriginalRawAttributeByteSHA256:ah,actualRawAttributesAndRebasedIndicesExact:true});vo+=v;io+=it;
  }
  require(vo===geom.attributes.position.count&&io===geom.index.count&&vo===group.actualOriginalV&&io===group.actualOriginalT*3,'merged size mismatch');
  const bytes=attributeBytes(geom);batchBytes+=bytes;
  const allAttrHashes={};for(const [k,a]of Object.entries(geom.attributes))allAttrHashes[k]=await hash(a.array);
  rows.push({groupID:group.groupID,actualSourceOwnerCount:zz.length,actualMergedV:vo,actualMergedT:io/3,actualMergedIndexType:geom.index.array.constructor.name,actualMergedIndexSHA256:await hash(geom.index.array),actualMergedAttributeByteSHA256:allAttrHashes,actualMergedAttributeAndIndexBytes:bytes,actualPerAttributeBytes:ownArrays(geom),actualMergedIndexBytes:geom.index.array.byteLength,actualReusesExistingSourceSkeleton:true,actualOriginalOwnerRanges:owners});verifyMS+=performance.now()-t1;batches.push({mesh,groupID:group.groupID});
 }
 require(batches.length===cfg.groups.length&&mapped.size===cfg.groupedOwners,'batch roster mismatch');
 for(const {o}of originals)if(o.isSkinnedMesh)o.frustumCulled=false;
 function toggle(B){for(const {n,o}of originals)o.visible=mapped.has(n)?!B:originalFlags.get(n).visible;for(const b of batches)b.mesh.visible=B;scene.updateMatrixWorld(true);for(const s of allSkins)s.update()}
 function world(B){const a=new Float32Array(sourceV*3);const v=new T.Vector3();let j=0;for(const {n,o}of originals){const b=B?mapped.get(n):null;const z=b?b.mesh:o,off=b?b.vertexOffset:0;for(let i=0;i<o.geometry.attributes.position.count;i++){z.getVertexPosition(i+off,v);v.applyMatrix4(z.matrixWorld);require(Number.isFinite(v.x+v.y+v.z),'nonfinite source/batch world');a[j++]=v.x;a[j++]=v.y;a[j++]=v.z}}require(j===a.length,'world vertex count');return a}
 toggle(false);const w0=world(false);toggle(true);const wb=world(true);require(arrExact(w0,wb),'actual source/B rest world mismatch before held');toggle(false);
 window.CANDIDATE={scope:'One actual reversible runtime B on immutable native original source, owner-range map and original attributes and rebased numeric source triangles exact. Source retained whole; batch uses existing real source skeleton references/material objects, no model export. B generated and actual native candidate receipt frozen before held roster passed to renderer.',actualRuntimeThreeRevision:T.REVISION,actualSourceOwnerCount:originals.length,actualNativeSourceV:sourceV,actualSourceT:sourceT,actualGroupCount:batches.length,actualGroupedOwners:mapped.size,actualProspectiveStockDrawCount:originals.length-mapped.size+batches.length,actualCandidateGroupedV:rows.reduce((v,z)=>v+z.actualMergedV,0),actualCandidateGroupedT:rows.reduce((v,z)=>v+z.actualMergedT,0),actualWholeSourceRetainedAttributeAndIndexBytes:sourceBytes,actualAdditionalBatchAttributeAndIndexBytes:batchBytes,actualExistingSkeletonObjectCount:allSkins.size,actualBatchNewSkeletonObjectCount:0,actualConstructionMilliseconds:buildMS,actualOwnerVerificationMilliseconds:verifyMS,actualNativeRestWorldFloat32SHA256BothExact:await hash(w0),actualOwnerRangesAndGeometry:rows};document.title='CANDIDATE READY';
 window.runHeld=async held=>{
  require(held.candidateReceiptSHA256&&held.candidateFreezeSHA256,'actual frozen candidate receipt not supplied');
  const S=held.resolution,renderer=new T.WebGLRenderer({antialias:true,preserveDrawingBuffer:true,alpha:false});renderer.setPixelRatio(1);renderer.setSize(S,S,false);renderer.outputColorSpace=T.SRGBColorSpace;renderer.toneMapping=T.NoToneMapping;renderer.shadowMap.enabled=false;document.body.appendChild(renderer.domElement);const gl=renderer.getContext();
  scene.add(new T.HemisphereLight(0xffffff,0xa4a4b1,1.55));const light=new T.DirectionalLight(0xfff8ee,2);scene.add(light);scene.add(light.target);
  window.FRAME_DATA=[];const rec=[],times=[];
  function pose(c){for(const[o,[p,q,s,m]]of rest){o.position.copy(p);o.quaternion.copy(q);o.scale.copy(s);if(m)o.morphTargetInfluences.splice(0,m.length,...m)}
   let mixer=null;if(c.clip){mixer=new T.AnimationMixer(g.scene);const an=g.animations.find(x=>x.name===c.clip);require(!!an,'actual native clip absent');mixer.clipAction(an).setLoop(T.LoopOnce,1).play();mixer.setTime(c.time)}
   let explicit=0;for(const [name,w]of Object.entries(c.morphs??{}))for(const {o}of originals){const i=o.morphTargetDictionary?.[name];if(i!==undefined){o.morphTargetInfluences[i]=w;explicit++}}
   require(!Object.keys(c.morphs??{}).length||explicit>0,'missing native explicit target');scene.updateMatrixWorld(true);for(const sk of allSkins)sk.update();
   const anchor=g.scene.getObjectByName(c.anchor);require(!!anchor,'native camera anchor absent');const target=anchor.getWorldPosition(new T.Vector3()).add(new T.Vector3(...c.offset));const yaw=c.yaw*Math.PI/180,p=c.pitch*Math.PI/180,d=new T.Vector3(Math.sin(yaw)*Math.cos(p),Math.sin(p),Math.cos(yaw)*Math.cos(p)),right=new T.Vector3(Math.cos(yaw),0,-Math.sin(yaw)),u=new T.Vector3().crossVectors(d,right),s=c.span/2,cam=new T.OrthographicCamera(-s,s,s,-s,.001,20);cam.up.copy(u);cam.position.copy(target).addScaledVector(d,3);cam.lookAt(target);cam.updateMatrixWorld(true);light.position.copy(target).add(new T.Vector3(-.8,1.5,2));light.target.position.copy(target);light.target.updateMatrixWorld(true);return{cam,mixer,camera:{target:target.toArray(),right:right.toArray(),up:u.toArray(),toward:d.toArray(),span:c.span},actualExplicitMorphRows:explicit,actualActiveMorphMeshCount:originals.filter(x=>x.o.morphTargetInfluences?.some(y=>y!==0)).length};
  }
  function render(a){const t=performance.now();renderer.render(scene,a.cam);gl.finish();return{ms:performance.now()-t,calls:renderer.info.render.calls,triangles:renderer.info.render.triangles}}
  for(const c of held.cases){
   const a=pose(c);
   for(const arm of ['A','B']){
    const B=arm==='B';toggle(B);const r=render(a),rgba=new Uint8Array(S*S*4);gl.readPixels(0,0,S,S,gl.RGBA,gl.UNSIGNED_BYTE,rgba);const w=world(B);const frames={color:await encode(rgba),world:await encode(new Uint8Array(w.buffer))},id=arm+'-'+c.id;
    rec.push({id,arm,actualCase:c,actualCamera:a.camera,actualActiveMorphMeshCount:a.actualActiveMorphMeshCount,actualExplicitMorphRows:a.actualExplicitMorphRows,actualDrawCalls:r.calls,actualDrawTriangles:r.triangles,actualRenderMs:r.ms,actualWorldF32SHA256:frames.world.sha256,actualGBufferHashes:{color:frames.color.sha256,world:frames.world.sha256}});window.FRAME_DATA.push({id,frames});window.PROGRESS=id;await pause()
   }
   a.mixer?.stopAllAction();
  }
  // Time two warm matched complete sequences, independent of quality hashing/readback.
  for(let rep=0;rep<held.warmOrders.length;rep++)for(const c of held.cases){
   for(const arm of held.warmOrders[rep]){
    const start=performance.now();const a=pose(c),afterPose=performance.now();toggle(arm==='B');const afterSwitch=performance.now(),r=render(a),end=performance.now();times.push({rep,case:c.id,arm,actualPoseCameraMs:afterPose-start,actualVisibilitySwitchMs:afterSwitch-afterPose,actualRenderMs:r.ms,actualCombinedMs:end-start,actualDrawCalls:r.calls,actualDrawTriangles:r.triangles});a.mixer?.stopAllAction()
   }await pause()
  }
  // Restore native source edit owners and eliminate ephemeral groups.
  pose(held.cases[0]);toggle(false);for(const b of batches){b.mesh.parent.remove(b.mesh);b.mesh.geometry.dispose()}
  for(const {n,o}of originals){const z=originalFlags.get(n);o.visible=z.visible;o.frustumCulled=z.frustum;require(o.parent===originalParent.get(n)&&o.geometry===z.geometry&&o.material===z.material&&o.visible===z.visible&&o.frustumCulled===z.frustum,'source authoring owner or state not restored')}
  scene.updateMatrixWorld(true);for(const s of allSkins)s.update();const restored=world(false),h=await hash(restored);require(h===window.CANDIDATE.actualNativeRestWorldFloat32SHA256BothExact,'restoration world not exact');
  window.RECEIPT={scope:'Actual same ordinary stock source native scene, one reversible B, owner-range indexed world array readback and all actual full stock frames fixed native pose/camera. No custom shader, no source authoring mesh/node/material changes. Source A/B no-cull skins and common renderer, timings before separate quality readbacks. Original source visibility/frustum state restored.',actualCandidateReceiptSHA256:held.candidateReceiptSHA256,actualCandidateFreezeSHA256:held.candidateFreezeSHA256,actualStockRenderer:'Three r'+T.REVISION+' CPU SwiftShader standard WebGLRenderer',actualSourceOwnersAfterRestoration:originals.length,actualTemporaryMergedMeshesRemoved:batches.length,actualSourceOriginalParentGeometryMaterialObjectsAndFlagsRestored:true,actualSourceRestoredWorldFloat32SHA256:h,records:rec,warmTimings:times};document.title='READY'
 };
})().catch(e=>{window.CANDIDATE={error:String(e),stack:e.stack};document.title='FAILED';console.error(e)})
