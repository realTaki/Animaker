import * as T from 'three';import {GLTFLoader} from 'three/examples/jsm/loaders/GLTFLoader.js';
const cfg=window.CFG,S=cfg.fineResolution;const renderer=new T.WebGLRenderer({antialias:false,preserveDrawingBuffer:true,alpha:false});renderer.setPixelRatio(1);renderer.outputColorSpace=T.SRGBColorSpace;renderer.toneMapping=T.NoToneMapping;renderer.setSize(S,S,false);document.body.appendChild(renderer.domElement);
const gl=renderer.getContext(),scene=new T.Scene(),bg=new T.Color(0xf7f4ee),black=new T.Color(0);scene.background=bg;scene.add(new T.HemisphereLight(0xffffff,0xa4a4b1,1.55));const light=new T.DirectionalLight(0xfff8ee,2);scene.add(light);scene.add(light.target);
const pause=()=>new Promise(x=>setTimeout(x,0)),hash=async a=>[...new Uint8Array(await crypto.subtle.digest('SHA-256',a.buffer.slice(a.byteOffset,a.byteOffset+a.byteLength)))].map(v=>v.toString(16).padStart(2,'0')).join('');const bytes=a=>new Uint8Array(a.buffer,a.byteOffset,a.byteLength);
async function encode(a){const b=new Uint8Array(await new Response(new Blob([a]).stream().pipeThrough(new CompressionStream('gzip'))).arrayBuffer());let q=[];for(let i=0;i<b.length;i+=16384)q.push(String.fromCharCode(...b.subarray(i,i+16384)));return {sha256:await hash(a),gzipBase64:btoa(q.join('')),uncompressedBytes:a.length}}
const load=b=>new Promise((y,n)=>new GLTFLoader().parse(Uint8Array.from(atob(b),v=>v.charCodeAt(0)).buffer,'',y,n));
function idcolor(id){return new T.Color().setRGB((id&255)/255,((id>>8)&255)/255,((id>>16)&255)/255,T.SRGBColorSpace)}
(async()=>{
 window.FRAME_DATA=[];window.UV_DATA={};const records=[],roles={};
 for(const key of cfg.qualityOrder){
  const [role,arm]=key.split('-'),g=await load(cfg.assets[key]),rest=new Map(),parts=[],skeletons=new Set();scene.add(g.scene);
  g.scene.traverse(o=>{rest.set(o,[o.position.clone(),o.quaternion.clone(),o.scale.clone(),o.morphTargetInfluences?.slice()]);if(o.isMesh){const id=g.parser.associations.get(o)?.nodes;if(id===undefined||Array.isArray(o.material)||o.material.transparent||o.material.alphaTest!==0||!o.material.depthWrite||!o.material.depthTest)throw Error('unqualified opaque native source mesh');parts.push({id,o,mat:o.material});if(o.isSkinnedMesh){o.frustumCulled=false;skeletons.add(o.skeleton)}}});
  parts.sort((a,b)=>a.id-b.id);if(new Set(parts.map(x=>x.id)).size!==parts.length)throw Error('one native owner per mesh required');const ids=new Map(parts.map(x=>[x.id,x]));
  for(const z of parts)z.idMat=new T.MeshBasicMaterial({color:idcolor(z.id+1),side:z.mat.side,depthWrite:z.mat.depthWrite,depthTest:z.mat.depthTest,depthFunc:z.mat.depthFunc,toneMapped:false});
  const meta={nativeNodes:parts.map(z=>[z.id,z.o.name,z.o.geometry.attributes.position.count,z.o.geometry.index.count/3]),actualNativeV:parts.reduce((a,z)=>a+z.o.geometry.attributes.position.count,0),actualNativeT:parts.reduce((a,z)=>a+z.o.geometry.index.count/3,0),actualMeshCount:parts.length,actualLoadedSkinCount:skeletons.size,actualClipNames:g.animations.map(a=>a.name),activeUV:[]};
  const isNormal=cfg.activeOwners[role].some(z=>z.textureKind==='normal');if(isNormal&&parts.length!==1)throw Error('normal scope one source owner only');
  window.UV_DATA[key]={};
  for(const x of cfg.activeOwners[role]){
   const z=ids.get(x.nodeID);if(!z)throw Error('selected native texture owner absent');const a=z.o.geometry.getAttribute(x.loaderAttributeName),tex=x.textureKind==='normal'?z.mat.normalMap:z.mat.map;if(!a||!tex||tex.channel!==x.uvSet||a.itemSize!==2)throw Error('selected actual source texture/UV channel mismatch');
   tex.updateMatrix();const raw=bytes(a.array),de=new Float32Array(a.count*2);for(let i=0;i<a.count;i++){de[2*i]=a.getX(i);de[2*i+1]=a.getY(i);}
   window.UV_DATA[key][String(x.nodeID)]={raw:await encode(raw),decoded:await encode(bytes(de))};
   const record={nodeID:x.nodeID,loaderAttributeName:x.loaderAttributeName,textureKind:x.textureKind,rawHash:await hash(raw),decodedHash:await hash(bytes(de)),rawConstructor:a.array.constructor.name,normalized:a.normalized,count:a.count,itemSize:a.itemSize,rawBytes:a.array.byteLength,actualTexture:{imageWidth:tex.image.width,imageHeight:tex.image.height,channel:tex.channel,offset:tex.offset.toArray(),repeat:tex.repeat.toArray(),rotation:tex.rotation,center:tex.center.toArray(),matrix:tex.matrix.toArray(),flipY:tex.flipY,colorSpace:tex.colorSpace,wrapS:tex.wrapS,wrapT:tex.wrapT,minFilter:tex.minFilter,magFilter:tex.magFilter}};
   if(x.textureKind==='normal'){record.actualNormalScale=z.mat.normalScale.toArray();record.actualNormalMapType=z.mat.normalMapType;z.plain=new T.MeshNormalMaterial({side:z.mat.side});z.mapped=new T.MeshNormalMaterial({side:z.mat.side,normalMap:tex,normalMapType:z.mat.normalMapType,normalScale:z.mat.normalScale.clone()});}
   meta.activeUV.push(record)
  }
  roles[key]=meta;
  for(const c of cfg.cases.filter(v=>v.role===role)){
   for(const[o,[p,q,s,m]]of rest){o.position.copy(p);o.quaternion.copy(q);o.scale.copy(s);if(m)o.morphTargetInfluences.splice(0,m.length,...m)}
   let mixer=null;if(c.clip){mixer=new T.AnimationMixer(g.scene);const an=g.animations.find(a=>a.name===c.clip);if(!an)throw Error('unknown source native clip');mixer.clipAction(an).setLoop(T.LoopOnce,1).play();mixer.setTime(c.time)}
   let explicit=0;for(const[name,w]of Object.entries(c.morphs??{}))for(const{o}of parts){const i=o.morphTargetDictionary?.[name];if(i!==undefined){o.morphTargetInfluences[i]=w;explicit++}}
   if(Object.keys(c.morphs??{}).length&&!explicit)throw Error('unknown source native morph');
   scene.updateMatrixWorld(true);for(const s of skeletons)s.update();let target;if(c.target)target=new T.Vector3(...c.target);else{const a=g.scene.getObjectByName(c.anchor);if(!a)throw Error('no source camera anchor');target=a.getWorldPosition(new T.Vector3()).add(new T.Vector3(...c.offset))}
   const yaw=c.yaw*Math.PI/180,p=c.pitch*Math.PI/180,d=new T.Vector3(Math.sin(yaw)*Math.cos(p),Math.sin(p),Math.cos(yaw)*Math.cos(p)),right=new T.Vector3(Math.cos(yaw),0,-Math.sin(yaw)),u=new T.Vector3().crossVectors(d,right),s=c.span/2,cam=new T.OrthographicCamera(-s,s,s,-s,.001,20);cam.up.copy(u);cam.position.copy(target).addScaledVector(d,3);cam.lookAt(target);cam.updateMatrixWorld(true);light.position.copy(target).add(new T.Vector3(-.8,1.5,2));light.target.position.copy(target);light.target.updateMatrixWorld(true);
   const frames={},timing={},draws={};const modes=isNormal?['color','owner','plain','mapped']:['color','owner'];
   for(const mode of modes){for(const z of parts)z.o.material=mode==='owner'?z.idMat:mode==='plain'?z.plain:mode==='mapped'?z.mapped:z.mat;scene.background=mode==='owner'?black:bg;const t=performance.now();renderer.render(scene,cam);gl.finish();const raw=new Uint8Array(S*S*4);gl.readPixels(0,0,S,S,gl.RGBA,gl.UNSIGNED_BYTE,raw);timing[mode]=performance.now()-t;draws[mode]=[renderer.info.render.calls,renderer.info.render.triangles];frames[mode]=await encode(raw);}
   for(const z of parts)z.o.material=z.mat;scene.background=bg;
   const world=new Float32Array(meta.actualNativeV*3),v=new T.Vector3();let j=0;for(const {o}of parts)for(let i=0;i<o.geometry.attributes.position.count;i++){o.getVertexPosition(i,v);v.applyMatrix4(o.matrixWorld);if(!Number.isFinite(v.x+v.y+v.z))throw Error('nonfinite native actual world');world[j++]=v.x;world[j++]=v.y;world[j++]=v.z}
   frames.world=await encode(bytes(world));const id=key+'-'+c.id;records.push({id,role,arm,sourceCase:c,actualCameraTarget:target.toArray(),actualExplicitMorphRows:explicit,actualGBufferHashes:Object.fromEntries(Object.entries(frames).map(([k,v])=>[k,v.sha256])),actualRenderReadMilliseconds:timing,actualDraws:draws});window.FRAME_DATA.push({id,frames});mixer?.stopAllAction();window.PROGRESS=id;await pause()
  }
  scene.remove(g.scene);for(const z of parts){z.o.geometry.dispose();z.idMat.dispose();z.plain?.dispose();z.mapped?.dispose();for(const v of Object.values(z.mat))if(v?.isTexture)v.dispose();z.mat.dispose()}for(const s of skeletons)s.dispose();await pause()
 }
 window.RECEIPT={backend:'Three r'+T.REVISION+' actual stock color, original unmodified normalMap mapped versus plain diagnostic on source single owner, opaque native owner mask, direct world, no skin cull',roles,records};document.title='READY'
})().catch(e=>{window.RECEIPT={error:String(e),stack:e.stack,progress:window.PROGRESS};document.title='FAILED';console.error(e)});
