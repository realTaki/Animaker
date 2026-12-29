import * as T from 'three';import {GLTFLoader} from 'three/examples/jsm/loaders/GLTFLoader.js';
const cfg=window.CFG,loader=new GLTFLoader(),size=320,ren=new T.WebGLRenderer({antialias:false,preserveDrawingBuffer:true});
ren.setPixelRatio(1);ren.setSize(size,size);ren.outputColorSpace=T.SRGBColorSpace;ren.toneMapping=T.NoToneMapping;document.body.style.margin=0;document.body.appendChild(ren.domElement);
const scene=new T.Scene();scene.background=new T.Color(0xe7e6e4);scene.add(new T.HemisphereLight(0xffffff,0xa5a4ad,1.6));let sun=new T.DirectionalLight(0xfff8ee,1.6);sun.position.set(-2,3,4);scene.add(sun);
const gl=ren.getContext(),buf=s=>Uint8Array.from(atob(s),c=>c.charCodeAt(0)).buffer,parse=b=>new Promise((ok,no)=>loader.parse(b,'',ok,no)),sha=async arr=>Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',arr.buffer.slice(arr.byteOffset,arr.byteOffset+arr.byteLength))),x=>x.toString(16).padStart(2,'0')).join('');
function cam(q,yaw){let a=yaw*Math.PI/180,n=new T.Vector3(Math.sin(a),0,Math.cos(a)),s=q.span/2,t=new T.Vector3(...q.center),c=new T.OrthographicCamera(-s,s,s,-s,.001,20);c.position.copy(t).addScaledVector(n,3);c.lookAt(t);return c}
function getMeshes(g){let by=new Map(),rest=new Map(),mats=new Map(),norms=new Map();g.scene.traverse(o=>{if(o.isMesh){let a=g.parser.associations.get(o);if(a?.meshes!==undefined)by.set(a.meshes,o);if(o.morphTargetInfluences)rest.set(o,o.morphTargetInfluences.slice());mats.set(o,o.material);if(Array.isArray(o.material))throw Error('unexpected multiple source mesh materials');norms.set(o,new T.MeshNormalMaterial({side:o.material.side}));}});return {by,rest,mats,norms}}
function seek(g,maps,s){for(const[o,v]of maps.rest)o.morphTargetInfluences.splice(0,v.length,...v);let mix=null;if(s.clip){let c=g.animations.find(x=>x.name===s.clip);mix=new T.AnimationMixer(g.scene);let a=mix.clipAction(c);a.setLoop(T.LoopOnce,1);a.clampWhenFinished=true;a.play();mix.setTime(s.time);}
 for(const [o,v]of maps.rest)for(const[n,w]of Object.entries(s.morphs||{})){let i=o.morphTargetDictionary?.[n];if(i!==undefined)o.morphTargetInfluences[i]=w;}
 g.scene.updateMatrixWorld(true);g.scene.traverse(o=>{if(o.isSkinnedMesh)o.skeleton.update()});return mix}
function mode(maps,n){for(const[o,v]of maps.mats)o.material=n==='normal'?maps.norms.get(o):v}
function boardState(role,label){return role==='Pilot'?['Lips 1','Blink 2/3 + lips'].includes(label):['Joyful smile peak','Natural blink peak'].includes(label)}
function dispose(g,maps){let geo=new Set(),mat=new Set(),tex=new Set();g.scene.traverse(o=>{if(o.isMesh){geo.add(o.geometry);mat.add(o.material)}});for(const m of maps.mats.values()){mat.add(m);for(const v of Object.values(m))if(v?.isTexture)tex.add(v)}for(const m of maps.norms.values())mat.add(m);for(const v of geo)v.dispose();for(const v of mat)v.dispose();for(const v of tex)v.dispose();ren.renderLists.dispose()}
(async()=>{let receipt={three:T.REVISION,renderer:'ordinary stock GLTFLoader renderer, same camera and standard normal debug',roles:{},boards:[]};
for(const[role,data]of Object.entries(cfg.roles)){
 let cacheP={},cachePixels={},r={arms:{},paired:[]};
 for(const[arm,asset]of Object.entries(data.assets)){
  const bytes=buf(asset);let t0=performance.now(),g=await parse(bytes),parseMs=performance.now()-t0,maps=getMeshes(g);scene.add(g.scene);let st={parseMs,actualNativeMeshes:maps.by.size,actualClips:Object.fromEntries(g.animations.map(x=>[x.name,x.tracks.length])),allMorphHashRows:[],decodedTypedMorphBytes:0,actualStates:[]};
  for(const[n,m]of Object.entries(data.meshes)){
   let o=maps.by.get(m.mesh);if(!o)throw Error('missing mesh '+n);if(o.geometry.attributes.position.count!==m.actual_vertices||o.geometry.index.count/3!==m.actual_triangles)throw Error('native P/I count '+n);
   for(const x of m.actual_target_expected_raw_hashes){
    let arr=o.geometry.morphAttributes[x.attribute][x.target].array;let h=await sha(arr);st.allMorphHashRows.push({mesh:n,target:x.target,attribute:x.attribute,rows:arr.length/3,sha256:h,expected:x.source_raw_sha256,matches:h===x.source_raw_sha256});st.decodedTypedMorphBytes+=arr.byteLength
   }
   if(m.source_native_morph_names.length!==Object.keys(o.morphTargetDictionary||{}).length)throw Error('target name roster '+n);
   for(let i=0;i<m.source_native_morph_names.length;i++)if(o.morphTargetDictionary[m.source_native_morph_names[i]]!==i)throw Error('target semantic name index '+n);
  }
  st.allMorphRawHashesMatch=st.allMorphHashRows.every(x=>x.matches);
  for(let f=0;f<data.states.length;f++){
   let x=data.states[f],ss=x.state,mix=seek(g,maps,ss);let actual=[],maxCPU=0,rows=0;
   for(const[n,o0]of Object.entries(data.meshes)){let o=maps.by.get(o0.mesh),q=new Float32Array(buf(x.expected_cpu_source_world_P[n])),v=new T.Vector3();for(let j=0;j<o0.stock_read_ids.length;j++){
    o.getVertexPosition(o0.stock_read_ids[j],v);o.localToWorld(v);actual.push(v.x,v.y,v.z);rows++;maxCPU=Math.max(maxCPU,Math.hypot(v.x-q[j*3],v.y-q[j*3+1],v.z-q[j*3+2])*1000)
   }}
   let maxAB=0;if(arm==='A')cacheP[f]=new Float64Array(actual);else{let a=cacheP[f];if(a.length!==actual.length)throw Error('paired pose row mismatch');for(let j=0;j<a.length;j+=3)maxAB=Math.max(maxAB,Math.hypot(a[j]-actual[j],a[j+1]-actual[j+1],a[j+2]-actual[j+2])*1000);delete cacheP[f]}
   st.actualStates.push({label:ss.label,clip:ss.clip,time:ss.time,nativeRows:rows,maxCPUReferenceMm:maxCPU,maxPairedABMm:arm==='B'?maxAB:null});
   for(const mm of ['ordinary','normal']){
    mode(maps,mm);
    for(const yaw of data.camera.yaws){
     const key=f+'|'+mm+'|'+yaw;ren.render(scene,cam(data.camera,yaw));gl.finish();let pixels=new Uint8Array(size*size*4);gl.readPixels(0,0,size,size,gl.RGBA,gl.UNSIGNED_BYTE,pixels);let h=await sha(pixels);
     if(arm==='A')cachePixels[key]={pixels,sha:h};else{let a=cachePixels[key],count=0,n=0,max=0;for(let j=0;j<pixels.length;j+=4){let d=false;for(let k=0;k<4;k++){let q=Math.abs(a.pixels[j+k]-pixels[j+k]);if(q){d=true;n++;max=Math.max(max,q)}}if(d)count++}r.paired.push({state:ss.label,mode:mm,yaw,A_sha:a.sha,B_sha:h,differentPixels:count,differentChannels:n,maxChannelDifference:max});delete cachePixels[key]}
     if(boardState(role,ss.label)&&yaw===0)receipt.boards.push({role,arm,state:ss.label,mode:mm,yaw,png:ren.domElement.toDataURL('image/png').split(',')[1]});
    }
   }
   mode(maps,'ordinary');if(mix)mix.stopAllAction();
  }
  st.actualTotalStageMs=performance.now()-t0;r.arms[arm]=st;scene.remove(g.scene);dispose(g,maps);
 }
 receipt.roles[role]=r;
}
window.RECEIPT=receipt;document.title='READY';
})().catch(e=>{window.ERROR=String(e.stack||e);console.error(e);document.title='FAILED'})
