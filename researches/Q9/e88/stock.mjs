import * as T from 'three';import {GLTFLoader} from 'three/examples/jsm/loaders/GLTFLoader.js';
const cfg=window.CFG,loader=new GLTFLoader(),cell=285,WW=cell*4,HH=cell*5;
const scene=new T.Scene();scene.background=new T.Color(0xeeece8);scene.add(new T.HemisphereLight(0xffffff,0x90909c,1.5));let sun=new T.DirectionalLight(0xfff8ef,2);sun.position.set(-3,5,4);scene.add(sun);
const ren=new T.WebGLRenderer({antialias:true,preserveDrawingBuffer:true});ren.setSize(WW,HH);ren.setScissorTest(true);ren.outputColorSpace=T.SRGBColorSpace;ren.toneMapping=T.NoToneMapping;document.body.style.margin=0;document.body.appendChild(ren.domElement);
const bytes=s=>{let raw=atob(s),d=new Uint8Array(raw.length);for(let i=0;i<raw.length;i++)d[i]=raw.charCodeAt(i);return d.buffer},parse=s=>new Promise((ok,no)=>loader.parse(bytes(s),'',ok,no));
const body=['Torso','Legs','Coat'],lowerNames=new Set(cfg.lowerTrackNames);
function camera(mode){let c0=new T.Vector3(0,.87,.02),span=1.86,d=mode===0?new T.Vector3(0,.02,1):new T.Vector3(1,.02,0),s=span/2,c=new T.OrthographicCamera(-s,s,s,-s,.001,8);c.position.copy(c0).addScaledVector(d.normalize(),3);c.lookAt(c0);return c;}
function sourceActions(g,t){
 const upper=g.animations.find(q=>q.name==='Run_Guard'),lower=g.animations.find(q=>q.name==='Run_Loop'),m=new T.AnimationMixer(g.scene),mask=lower.tracks.filter(q=>lowerNames.has(q.name));
 if(mask.length!==10||upper.tracks.length!==43||upper.tracks.some(q=>lowerNames.has(q.name)))throw Error('native disjoint source mask');
 const lc=new T.AnimationClip('actual-source-lower-disjoint',lower.duration,mask),la=m.clipAction(lc),ua=m.clipAction(upper);
 la.setLoop(T.LoopRepeat,Infinity);la.play();ua.setLoop(T.LoopOnce,1);ua.clampWhenFinished=true;ua.play();m.setTime(t);
 return {m,lowerTime:la.time,upperTime:ua.time,lowerTracks:mask.length,upperTracks:upper.tracks.length,actualSourceLowerDuration:lc.duration,actualSourceUpperDuration:upper.duration};
}
function portable(g,t){const clip=g.animations.find(x=>x.name==='e88_portable_run_guard_layer'),m=new T.AnimationMixer(g.scene),action=m.clipAction(clip);action.setLoop(T.LoopOnce,1);action.clampWhenFinished=true;action.play();m.setTime(t);return {m,portableTime:action.time,portableTracks:clip.tracks.length,actualPortableDuration:clip.duration};}
(async()=>{
 const result={three:T.REVISION,arms:{},boardFrames:cfg.boardIndices.map(i=>cfg.roster[i].label),scope:'Actual original complete character geometry/scene loaded, generic ordinary body/clothing readback only. A actual stock two disjoint native action masks from original source; B standard single exported clip.'};
 let first={},armIndex=0;
 for(const arm of ['A','B']){
  const g=await parse(cfg.assets[arm]);scene.add(g.scene);let count=0,chosen={};g.scene.traverse(o=>{if(o.isMesh){count++;if(body.includes(o.name))chosen[o.name]=o;o.frustumCulled=false}});
  if(count!==34||Object.keys(chosen).length!==3||Object.values(chosen).some(o=>!o.isSkinnedMesh))throw Error('actual ordinary native body support');
  const st={meshCount:count,sourceNativeClips:g.animations.map(q=>q.name),bodyOwnerRawRows:Object.fromEntries(Object.entries(chosen).map(([k,o])=>[k,o.geometry.attributes.position.count])),readback:[]};
  for(let i=0;i<cfg.roster.length;i++){
   const rr=cfg.roster[i],p=arm==='A'?sourceActions(g,rr.time):portable(g,rr.time);g.scene.updateMatrixWorld(true);g.scene.traverse(o=>{if(o.isSkinnedMesh)o.skeleton.update()});
   const row={label:rr.label,actualTime:rr.time,action:{...p,m:undefined},body:{}};
   for(const [n,o] of Object.entries(chosen)){
    const ix=cfg.indices[n],expect=new Float32Array(bytes(cfg.expected[arm+'_'+n][i]));let v=new T.Vector3(),max=0,direct=0,store=arm==='A'?new Float64Array(ix.length*3):first[i+'_'+n];
    if(expect.length!==ix.length*3)throw Error('native body row count')
    for(let j=0;j<ix.length;j++){
      o.getVertexPosition(ix[j],v);o.localToWorld(v);max=Math.max(max,Math.hypot(v.x-expect[j*3],v.y-expect[j*3+1],v.z-expect[j*3+2]));
      if(arm==='A'){store[3*j]=v.x;store[3*j+1]=v.y;store[3*j+2]=v.z}
      else direct=Math.max(direct,Math.hypot(v.x-store[3*j],v.y-store[3*j+1],v.z-store[3*j+2]));
    }
    if(arm==='A')first[i+'_'+n]=store;
    row.body[n]={rows:ix.length,maxMm:max*1000,nativeDirectAmaxMm:arm==='B'?direct*1000:null};
   }
   st.readback.push(row);const j=cfg.boardIndices.indexOf(i);
   if(j>=0)for(let mode=0;mode<2;mode++){ren.setViewport((armIndex*2+mode)*cell,HH-(j+1)*cell,cell,cell);ren.setScissor((armIndex*2+mode)*cell,HH-(j+1)*cell,cell,cell);ren.render(scene,camera(mode))}
   p.m.stopAllAction();
  }
  result.arms[arm]=st;scene.remove(g.scene);armIndex++;
 }
 window.RECEIPT=result;document.title='READY';
})().catch(e=>{window.ERROR=String(e.stack||e);console.error(e);document.title='FAILED'});
