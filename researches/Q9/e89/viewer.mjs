import * as T from 'three';import {GLTFLoader} from 'three/examples/jsm/loaders/GLTFLoader.js';
const cfg=window.CFG,S=cfg.fineResolution;const renderer=new T.WebGLRenderer({antialias:false,preserveDrawingBuffer:true,alpha:false});renderer.setPixelRatio(1);renderer.outputColorSpace=T.SRGBColorSpace;renderer.toneMapping=T.NoToneMapping;renderer.setSize(S,S,false);document.body.appendChild(renderer.domElement);
const gl=renderer.getContext(),scene=new T.Scene(),bg=new T.Color(0xf7f4ee),black=new T.Color(0);scene.background=bg;scene.add(new T.HemisphereLight(0xffffff,0xa4a4b1,1.55));const light=new T.DirectionalLight(0xfff8ee,2);scene.add(light);scene.add(light.target);
const pause=()=>new Promise(x=>setTimeout(x,0)),hash=async a=>[...new Uint8Array(await crypto.subtle.digest('SHA-256',a.buffer.slice(a.byteOffset,a.byteOffset+a.byteLength)))].map(v=>v.toString(16).padStart(2,'0')).join('');
const bytes=a=>new Uint8Array(a.buffer,a.byteOffset,a.byteLength);
async function encode(a){const b=new Uint8Array(await new Response(new Blob([a]).stream().pipeThrough(new CompressionStream('gzip'))).arrayBuffer());let q=[];for(let i=0;i<b.length;i+=16384)q.push(String.fromCharCode(...b.subarray(i,i+16384)));return {sha256:await hash(a),gzipBase64:btoa(q.join('')),uncompressedBytes:a.length}}
const load=b=>new Promise((y,n)=>new GLTFLoader().parse(Uint8Array.from(atob(b),v=>v.charCodeAt(0)).buffer,'',y,n));
const attrRecord=async a=>({sha256:await hash(bytes(a.array)),type:a.array.constructor.name,normalized:a.normalized,count:a.count,itemSize:a.itemSize,byteLength:a.array.byteLength});
(async()=>{
 window.FRAME_DATA=[];window.WEIGHT_DATA={};const records=[],roles={};for(const [arm,b]of Object.entries(cfg.assets)){
  const g=await load(b),rest=new Map(),meshes=[];scene.add(g.scene);g.scene.traverse(o=>{rest.set(o,[o.position.clone(),o.quaternion.clone(),o.scale.clone(),o.morphTargetInfluences?.slice()]);if(o.isMesh)meshes.push(o)});
  if(meshes.length!==1||!meshes[0].isSkinnedMesh)throw Error('one native skinned source owner required');
  const o=meshes[0],id=g.parser.associations.get(o)?.nodes,s=o.skeleton,geom=o.geometry,mat=o.material;
  if(id!==60||Array.isArray(mat)||mat.transparent||mat.alphaTest!==0)throw Error('unqualified native actual opaque owner');
  o.frustumCulled=false; const mask=new T.MeshBasicMaterial({color:0xffffff,side:mat.side,toneMapped:false}),normal=new T.MeshNormalMaterial({side:mat.side}),sw=geom.getAttribute('skinWeight'),attrs={},morphs={};
  for(const [k,v]of Object.entries(geom.attributes))attrs[k]=await attrRecord(v);
  for(const [k,v]of Object.entries(geom.morphAttributes))morphs[k]=await Promise.all(v.map(attrRecord));
  window.WEIGHT_DATA[arm]=await encode(bytes(sw.array));
  roles[arm]={actualMeshCount:1,actualV:geom.attributes.position.count,actualT:geom.index.count/3,actualNode:id,actualMorphNames:Object.keys(o.morphTargetDictionary??{}),actualClipNames:g.animations.map(a=>a.name),actualJointCount:s.bones.length,actualAttributes:attrs,actualIndex:await attrRecord(geom.index),actualMorphAttributes:morphs};
  for(const c of cfg.cases){
   for(const[n,[p,q,t,m]]of rest){n.position.copy(p);n.quaternion.copy(q);n.scale.copy(t);if(m)n.morphTargetInfluences.splice(0,m.length,...m)}
   let mixer=null;if(c.clip){mixer=new T.AnimationMixer(g.scene);const an=g.animations.find(x=>x.name===c.clip);if(!an)throw Error('actual native clip missing');mixer.clipAction(an).setLoop(T.LoopOnce,1).play();mixer.setTime(c.time)}
   const map=cfg.controlMaps[arm],applied={};let basisUsed=false;
   for(const [name,w]of Object.entries(c.morphs)){if(map&&Object.hasOwn(map.coefficients,name)){basisUsed=true;for(const [i,bn]of map.basisNames.entries())applied[bn]=(applied[bn]??0)+map.coefficients[name][i]*w}else{if(map&&!map.passThroughNames.includes(name))throw Error('unknown native control');applied[name]=w}}
   for(const [name,w]of Object.entries(applied)){const i=o.morphTargetDictionary[name];if(i===undefined)throw Error('missing native applied morph');o.morphTargetInfluences[i]=w}
   scene.updateMatrixWorld(true);s.update();
   const t=new T.Vector3(...cfg.camera.target),yaw=c.yaw*Math.PI/180,p=c.pitch*Math.PI/180,d=new T.Vector3(Math.sin(yaw)*Math.cos(p),Math.sin(p),Math.cos(yaw)*Math.cos(p)),r=new T.Vector3(Math.cos(yaw),0,-Math.sin(yaw)),u=new T.Vector3().crossVectors(d,r),span=cfg.camera.spanM/2,cam=new T.OrthographicCamera(-span,span,span,-span,.001,20);
   cam.up.copy(u);cam.position.copy(t).addScaledVector(d,3);cam.lookAt(t);cam.updateMatrixWorld(true);light.position.copy(t).add(new T.Vector3(-.8,1.5,2));light.target.position.copy(t);light.target.updateMatrixWorld(true);
   const frames={},timing={};
   for(const mode of ['color','normal','mask']){const t0=performance.now();o.material=mode==='color'?mat:mode==='normal'?normal:mask;renderer.setRenderTarget(null);scene.background=mode==='mask'?black:bg;renderer.render(scene,cam);gl.finish();const raw=new Uint8Array(S*S*4);gl.readPixels(0,0,S,S,gl.RGBA,gl.UNSIGNED_BYTE,raw);timing[mode]=performance.now()-t0;frames[mode]=await encode(raw)}
   const world=new Float32Array(roles[arm].actualV*3),v=new T.Vector3();let j=0;for(let i=0;i<geom.attributes.position.count;i++){o.getVertexPosition(i,v);v.applyMatrix4(o.matrixWorld);if(!Number.isFinite(v.x+v.y+v.z))throw Error('nonfinite world vertex');world[j++]=v.x;world[j++]=v.y;world[j++]=v.z}
   frames.world=await encode(bytes(world));o.material=mat;scene.background=bg;mixer?.stopAllAction();const key=arm+'-'+c.id;records.push({id:key,arm,sourceCase:c,actualAppliedMorphs:applied,actualCamera:{target:t.toArray(),right:r.toArray(),up:u.toArray(),towardCamera:d.toArray(),spanM:cfg.camera.spanM},actualNativeWorldFloat32SHA256:frames.world.sha256,actualGBufferHashes:Object.fromEntries(Object.entries(frames).map(([k,v])=>[k,v.sha256])),actualRenderReadMilliseconds:timing});window.FRAME_DATA.push({id:key,frames});window.PROGRESS=key;await pause();
  }
  scene.remove(g.scene);geom.dispose();mask.dispose();normal.dispose();for(const v of Object.values(mat))if(v?.isTexture)v.dispose();mat.dispose();s.dispose();await pause();
 }
 window.RECEIPT={backend:'actual native standard Three r'+T.REVISION+' GLTFLoader, stock color, stock mesh-normal and solid white owner mask, direct world positions, disabled skin culling',roles,records};document.title='READY'
})().catch(e=>{window.RECEIPT={error:String(e),stack:e.stack,progress:window.PROGRESS};document.title='FAILED';console.error(e)})
