import * as T from 'three';import {GLTFLoader}from 'three/addons/loaders/GLTFLoader.js';
const O=await(await fetch('cameras.json')).json();const W=310,H=360,S=264,F=[0,45,86,115,138,176];
const mode=new URLSearchParams(location.search).get('mode')||'static',rows=mode==='static'?5:mode==='motion'?4:2,cols=mode==='static'?6:mode==='motion'?5:4;const renderer=new T.WebGLRenderer({antialias:true,alpha:false,preserveDrawingBuffer:true});renderer.setPixelRatio(1);renderer.setSize(W*cols,H*rows,false);renderer.outputColorSpace=T.SRGBColorSpace;renderer.setScissorTest(true);document.body.style.margin='0';document.body.append(renderer.domElement);
const scene=new T.Scene();scene.background=new T.Color('#ede8e2');scene.add(new T.HemisphereLight(0xfff8ee,0xb2a9a7,1.3));const key=new T.DirectionalLight(0xfff6e4,1.7);key.position.set(2,3,4);scene.add(key);const fill=new T.DirectionalLight(0xdde6ff,.9);fill.position.set(-4,2,1);scene.add(fill);
const clay=new T.MeshStandardMaterial({color:0xd4c9bb,roughness:.88,side:T.FrontSide}),wireClay=clay.clone();wireClay.polygonOffset=true;wireClay.polygonOffsetFactor=1;wireClay.polygonOffsetUnits=1;
const shaderColors={globe:new T.MeshStandardMaterial({color:0xedeeef,roughness:.85}),ears:new T.MeshStandardMaterial({color:0xeb917b,roughness:.85}),cavity:new T.MeshStandardMaterial({color:0x864050,roughness:.85,side:T.DoubleSide}),teeth:new T.MeshStandardMaterial({color:0xfdf5de,roughness:.85}),tongue:new T.MeshStandardMaterial({color:0xd46c86,roughness:.85})};
const cam=new T.OrthographicCamera(-W/S/2,W/S/2,H/S/2,-H/S/2,.03,20);
function draw(o,j,r,zoom=1,focus=null){let a=T.MathUtils.degToRad(o.yaw),right=new T.Vector3(Math.cos(a),0,-Math.sin(a)),at=new T.Vector3(0,o.centerY,0).addScaledVector(right,(W/2-o.centerX)/S);if(focus)at.set(...focus);
 cam.left=-W/S/2/zoom;cam.right=W/S/2/zoom;cam.top=H/S/2/zoom;cam.bottom=-H/S/2/zoom;cam.position.copy(at).add(new T.Vector3(Math.sin(a)*4,0,Math.cos(a)*4));cam.lookAt(at);cam.updateProjectionMatrix();cam.updateMatrixWorld(true);renderer.setViewport(j*W,(rows-r-1)*H,W,H);renderer.setScissor(j*W,(rows-r-1)*H,W,H);renderer.render(scene,cam);return {world:cam.matrixWorld.toArray(),projection:cam.projectionMatrix.toArray()}}
const sha=async b=>Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',b)),x=>x.toString(16).padStart(2,'0')).join('');
const rec={mode,arms:[],size:[W,H],sourceFrames:F,actualSourceYaws:F.map(i=>O.frames[i].yaw),camera:[]};
try{
 for(const [a,file] of ['Aplus.glb','B-modular-bare.glb'].entries()){
  const b=await(await fetch(file)).arrayBuffer(),g=await new GLTFLoader().parseAsync(b,'');scene.add(g.scene);g.scene.updateMatrixWorld(true);const ms=[];g.scene.traverse(m=>{if(m.isMesh)ms.push(m)});const association=g.parser.associations;const nmap=new Map();for(let i=0;i<g.parser.json.nodes.length;i++){const n=await g.parser.getDependency('node',i);n.traverse(m=>{if(m.isMesh&&!nmap.has(m))nmap.set(m,i)})}
  // Actual historic full role A+ bare-head ROI. Exact node names are used
  // rather than accidentally selecting descendants of root node0.
  const visible=m=>a===1||/^semantic_0(0[0-9]|[12][0-9]|3[0-3]|6[3-9]|7[0-5])_/.test(m.name)||m.name.startsWith('Aplus_');
  const outline=m=>/silhouette/.test(m.name);
  const orig=ms.map(m=>m.material),mixer=new T.AnimationMixer(g.scene);const arec={file,sha:await sha(b),actualVisibleMeshes:ms.filter(visible).map(m=>({name:m.name,T:m.geometry.index.count/3})),clips:g.animations.map(c=>c.name),motion:[]};
  function state(name,t){mixer.stopAllAction();ms.forEach(m=>{if(m.morphTargetInfluences)m.morphTargetInfluences.fill(0)});if(name){const clip=g.animations.find(c=>c.name===name);const ac=mixer.clipAction(clip).reset().setLoop(T.LoopOnce,1);ac.clampWhenFinished=true;ac.play();mixer.setTime(t)}g.scene.updateMatrixWorld(true)}
  function style(kind){ms.forEach((m,i)=>{m.visible=visible(m);m.material=kind==='color'?orig[i]:clay;if(kind!=='color'&&outline(m))m.visible=false})}
  const view={yaw:0,centerX:155,centerY:.4734848484848485};
  if(mode==='static'){
   state(null,0);style('color');for(let j=0;j<6;j++){rec.camera.push(draw(O.frames[F[j]],j,a))}
   style('clay');for(let j=0;j<6;j++){rec.camera.push(draw(O.frames[F[j]],j,a+2))}
   if(a===1){const wire=new T.Group();for(const m of ms){if(!visible(m))continue;const o=new T.LineSegments(new T.WireframeGeometry(m.geometry),new T.LineBasicMaterial({color:0x254262,depthTest:true,depthWrite:false,transparent:true,opacity:.55}));o.matrix.copy(m.matrixWorld);o.matrixAutoUpdate=false;wire.add(o)}scene.add(wire);ms.forEach(m=>{m.visible=visible(m);m.material=wireClay});for(let j=0;j<6;j++)draw(O.frames[F[j]],j,4);scene.remove(wire)}
  }else if(mode==='motion'){
   const poses=[[null,0],['Blink',.12],['Blink',.23],['Mouth',.18],['Mouth',.34]];
   for(const [i,[n,t]]of poses.entries()){
    state(n,t);style('color');for(let r=0;r<2;r++)draw({...view,yaw:r===0?0:35},i,a*2+r,1.25,[0,.29,.0])
    arec.motion.push({clip:n||'neutral',time:t,weights:ms.filter(m=>m.morphTargetInfluences&&visible(m)).map(m=>[m.name,m.morphTargetInfluences.slice()])})
   }
  }else if(mode==='parts'&&a===1){
   // Diagnostic isolation only. Every component rendered at actual unchanged
   // anatomical position; no explosion used for actual model acceptance.
   const vis=(pred)=>ms.forEach((m,i)=>{m.visible=pred(m.name);m.material=orig[i]});
   state(null,0);vis(n=>!n.includes('globe')&&!n.includes('teeth')&&!n.includes('tongue')&&!n.includes('recessed_oral'));draw(view,0,0,1.12,[0,.36,0]);draw({...view,yaw:45},1,0,1.12,[0,.36,0]);
   state('Blink',.23);vis(n=>n.includes('lid_wall')||n.includes('orbital_skin'));draw(view,2,0,1.4,[0,.34,.0]);
   state(null,0);vis(n=>n.includes('globe'));draw({...view,yaw:65},3,0,2.25,[0,.34,.24]);
   state('Mouth',.34);vis(n=>!(n.includes('teeth')||n.includes('tongue')||n.includes('recessed_oral')));draw(view,0,1,2.5,[0,.12,.24]);
   vis(n=>n.includes('mouth_lip')||n.includes('recessed_oral')||n.includes('teeth')||n.includes('tongue'));draw({...view,yaw:40},1,1,6.0,[0,.11,.32]);
   vis(n=>n.includes('teeth')||n.includes('tongue'));draw({...view,yaw:30},2,1,7.0,[0,.1,.32]);
   state(null,0);vis(n=>n.includes('ear_'));draw({...view,yaw:70},3,1,1.5,[0,.32,0]);
  }
  rec.arms.push(arec);scene.remove(g.scene)
 }
 rec.sha=rec.arms[1].sha;window.receipt=rec;window.capture=()=>renderer.domElement.toDataURL('image/png');document.title='READY';
}catch(e){window.captureError=String(e);document.title='ERROR';console.error(e)}
