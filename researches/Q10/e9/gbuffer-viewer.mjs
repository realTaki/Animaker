import * as T from 'three';
import {GLTFLoader} from 'three/examples/jsm/loaders/GLTFLoader.js';
const cfg=window.CFG,S=cfg.fineResolution;
const renderer=new T.WebGLRenderer({antialias:false,preserveDrawingBuffer:true,alpha:false});renderer.setPixelRatio(1);renderer.outputColorSpace=T.SRGBColorSpace;renderer.toneMapping=T.NoToneMapping;renderer.setSize(S,S,false);document.body.style.margin='0';document.body.appendChild(renderer.domElement);
const scene=new T.Scene(),rbg=new T.Color(0xf7f4ee);scene.background=rbg;scene.add(new T.HemisphereLight(0xffffff,0xa4a4b1,1.55));const light=new T.DirectionalLight(0xfff8ee,2);scene.add(light);scene.add(light.target);
const gl=renderer.getContext();const rt=new T.WebGLRenderTarget(S,S,{format:T.RGBAFormat,type:T.UnsignedByteType,depthBuffer:true,stencilBuffer:false,minFilter:T.NearestFilter,magFilter:T.NearestFilter,samples:0});rt.texture.colorSpace=T.NoColorSpace;
const l=new GLTFLoader(),load=b=>new Promise((a,j)=>l.parse(Uint8Array.from(atob(b),c=>c.charCodeAt(0)).buffer,'',a,j));const pause=()=>new Promise(res=>setTimeout(res,0));
const hex=async a=>[...new Uint8Array(await crypto.subtle.digest('SHA-256',a.buffer))].map(v=>v.toString(16).padStart(2,'0')).join('');
async function encode(a){const b=new Uint8Array(await new Response(new Blob([a]).stream().pipeThrough(new CompressionStream('gzip'))).arrayBuffer());let q=[];for(let i=0;i<b.length;i+=16384)q.push(String.fromCharCode(...b.subarray(i,i+16384)));return {sha256:await hex(a),gzipBase64:btoa(q.join('')),uncompressedBytes:a.length}}
(async()=>{
 window.FRAME_DATA=[];let rec=[],roleData={};
 for(const [role,b]of Object.entries(cfg.assets)){
  const g=await load(b),r=cfg.sourceRoles[role],rows=r.actualSemanticGroups,byid=new Map(rows.map(x=>[x.nativeNode,x])),byn=new Map(rows.map(x=>[x.nativeName.replaceAll(' ','_'),x])),parts=[],rest=new Map();
  g.scene.traverse(o=>{rest.set(o,[o.position.clone(),o.quaternion.clone(),o.scale.clone(),o.morphTargetInfluences?.slice()]);if(o.isMesh){let id=g.parser.associations.get(o)?.nodes,z=byid.get(id)??byn.get(o.name);if(!z)throw Error('No exact source owner '+o.name+' '+id);if(o.geometry.index.count/3!==z.actualT||o.geometry.attributes.position.count!==z.actualV||Array.isArray(o.material)||o.material.transparent||o.material.alphaTest!==0)throw Error('Opaque domain/geometry mismatch '+o.name);if(o.isSkinnedMesh)o.frustumCulled=false;const m=o.material,oid=z.ownerID;
   const owner=new T.MeshBasicMaterial({color:new T.Color().setRGB((oid&255)/255,((oid>>8)&255)/255,0),side:m.side,toneMapped:false});
   const normal=new T.MeshNormalMaterial({side:m.side,flatShading:true,toneMapped:false});
   const depth=new T.MeshDepthMaterial({side:m.side,depthPacking:T.RGBADepthPacking,toneMapped:false});
   parts.push({o,z,m,owner,normal,depth})}});
  if(parts.length!==rows.length||new Set(parts.map(a=>a.z.nativeNode)).size!==parts.length)throw Error('actual native source owner uniqueness '+role);
  roleData[role]={actualNativeOwners:parts.length,actualOpaqueAll:true,actualNativeOwnerMap:parts.map(a=>[a.z.nativeNode,a.z.ownerID,a.o.name,a.o.geometry.index.count/3]),actualMaterialSideCounts:parts.reduce((a,z)=>(a[String(z.m.side)]=(a[String(z.m.side)]??0)+1,a),{})};
  scene.add(g.scene);
  function pose(c){
   for(let [o,[p,q,s,m]]of rest){o.position.copy(p);o.quaternion.copy(q);o.scale.copy(s);if(m)o.morphTargetInfluences.splice(0,m.length,...m)}
   let mix=null;if(c.clip){mix=new T.AnimationMixer(g.scene);let a=g.animations.find(x=>x.name===c.clip);if(!a)throw Error('clip '+c.clip);mix.clipAction(a).setLoop(T.LoopOnce,1).play();mix.setTime(c.time);}
   let appliedMorph=0;for(let [n,w]of Object.entries(c.morphs??{})){for(let {o}of parts){let i=o.morphTargetDictionary?.[n];if(i!==undefined){o.morphTargetInfluences[i]=w;appliedMorph++}}}if(Object.keys(c.morphs??{}).length&&!appliedMorph)throw Error('Native morph absent');
   scene.updateMatrixWorld(true);for(const {o}of parts)if(o.isSkinnedMesh)o.skeleton.update();return {mix,appliedMorph,activeMorphMeshes:parts.filter(z=>z.o.morphTargetInfluences?.some(x=>x!==0)).length}
  }
  for(const c of cfg.cases.filter(x=>x.role===role)){
   const tm=performance.now(),p=pose(c);const t=new T.Vector3(...r.actualFixedHeadCameraTargetM),yaw=c.yaw*Math.PI/180,pitch=c.pitch*Math.PI/180,d=new T.Vector3(Math.sin(yaw)*Math.cos(pitch),Math.sin(pitch),Math.cos(yaw)*Math.cos(pitch)),right=new T.Vector3(Math.cos(yaw),0,-Math.sin(yaw)),up=new T.Vector3().crossVectors(d,right),span=r.actualHeadSkinHeightM*cfg.outputResolution/c.headPx,s=span/2;
   const camera=new T.OrthographicCamera(-s,s,s,-s,.1,6);camera.up.copy(up);camera.position.copy(t).addScaledVector(d,3);camera.lookAt(t);camera.updateMatrixWorld(true);light.position.copy(t).add(new T.Vector3(...c.lightDir));light.target.position.copy(t);light.target.updateMatrixWorld(true);
   const frames={},timings={};
   for(const mode of ['color','ambient','owner','depth','normal']){
    const t0=performance.now();const ordinary=mode==='color'||mode==='ambient';light.intensity=mode==='ambient'?0:2;for(let a of parts)a.o.material=ordinary?a.m:a[mode];
    if(ordinary){scene.background=rbg;renderer.setRenderTarget(null)}else{scene.background=new T.Color(mode==='depth'?0xffffff:0x000000);renderer.setRenderTarget(rt)}
    renderer.render(scene,camera);gl.finish();const x=new Uint8Array(S*S*4);
    if(ordinary)gl.readPixels(0,0,S,S,gl.RGBA,gl.UNSIGNED_BYTE,x);else renderer.readRenderTargetPixels(rt,0,0,S,S,x);
    timings[mode]=performance.now()-t0;frames[mode]=await encode(x);await pause()
   }
   light.intensity=2;for(let a of parts)a.o.material=a.m;renderer.setRenderTarget(null);scene.background=rbg;p.mix?.stopAllAction();
   window.FRAME_DATA.push({id:c.id,frames});rec.push({id:c.id,role,sourceCase:c,actualCamera:{target:t.toArray(),position:camera.position.toArray(),right:right.toArray(),up:up.toArray(),towardCamera:d.toArray(),spanM:span,near:camera.near,far:camera.far,fineResolution:S},actualNativeMorphRowsApplied:p.appliedMorph,actualActiveMorphMeshes:p.activeMorphMeshes,actualGBufferHashes:Object.fromEntries(Object.entries(frames).map(([k,v])=>[k,v.sha256])),actualRenderReadMs:timings,actualCaseWallMs:performance.now()-tm})
   window.PROGRESS=c.id;await pause()
  }
  scene.remove(g.scene);for(let a of parts){a.o.geometry.dispose();a.owner.dispose();a.depth.dispose();a.normal.dispose();for(let m of Object.values(a.m))if(m?.isTexture)m.dispose();a.m.dispose()}
 }
 window.RECEIPT={backend:'Three r'+T.REVISION+' actual ordinary native direct+ambient RGB and ambient-only plus depth/flat-normal/owner passes, all OPAQUE, no default skinned cull',roleData,records:rec};document.title='READY';
})().catch(e=>{window.RECEIPT={error:String(e),stack:e.stack,progress:window.PROGRESS};document.title='FAILED';console.error(e)})
