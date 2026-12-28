import * as T from 'three';
import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js';
const role=new URLSearchParams(location.search).get('role');if(!['pilot','willow'].includes(role))throw Error('role');
const G=await(await fetch('guides.json')).json(),S=await(await fetch('source-observations.json')).json(),g=G[role],s=S[role],W=role==='pilot'?300:330,H=s.imageSize[1],ppm=s.figureHeightPx/(g.worldMax[1]-g.worldMin[1]),cy=g.worldMin[1]+(s.views[0].soleY-H/2)/ppm;
const renderer=new T.WebGLRenderer({antialias:true,preserveDrawingBuffer:true});renderer.setSize(9*W,3*H,false);renderer.outputColorSpace=T.SRGBColorSpace;renderer.toneMapping=T.NoToneMapping;renderer.setScissorTest(true);document.body.style.margin='0';document.body.appendChild(renderer.domElement);
const scene=new T.Scene();scene.background=new T.Color(0xc6c8cc);const lamp=new T.DirectionalLight(0xfff7ea,2.15);lamp.position.set(-2,4,5);scene.add(lamp,new T.HemisphereLight(0xfff4e5,0x7e909f,1.15));
const target=new T.Vector3(g.footAnchorWorld[0],cy,g.footAnchorWorld[2]);const cam=new T.OrthographicCamera(-W/(2*ppm),W/(2*ppm),H/(2*ppm),-H/(2*ppm),.01,100);
const idCol=[0xff0000,0x00ff00,0x0000ff].map(c=>new T.MeshBasicMaterial({color:c,side:T.DoubleSide}));
const clipSpec=role==='pilot'?[['rest',null,0],['step','Walk_Loop',.465],['raised','Guard',.30],['crouch','Jump_Start',0]]:[['rest',null,0],['step','stride',.5],['raised','greet',.5],['crouch',null,0]];
const receipt={role,sha:'',arms:[],camera:{},size:[W,H],ppm,target:target.toArray(),actualPoseSpecs:clipSpec};
const sha=async b=>Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',b)),x=>x.toString(16).padStart(2,'0')).join('');
function render(j,k,yaw,id,mesh,selected,opposite,orig){
 scene.background=new T.Color(id?0:0xc6c8cc);mesh.forEach((m,i)=>{m.material=id?m===selected&&role==='pilot'?idCol:m===selected?idCol[0]:m===opposite?idCol[1]:idCol[2]:orig[i]});
 if(role==='pilot'){selected.geometry.clearGroups();if(id){const a=g.actualPanelTriangleCount*3;selected.geometry.addGroup(0,a,0);selected.geometry.addGroup(a,a,1);selected.geometry.addGroup(2*a,selected.geometry.index.count-2*a,2)}}
 const a=yaw*Math.PI/180;cam.position.set(target.x+5*Math.sin(a),target.y,target.z+5*Math.cos(a));cam.lookAt(target);cam.updateMatrixWorld(true);renderer.setViewport(k*W,(2-j)*H,W,H);renderer.setScissor(k*W,(2-j)*H,W,H);renderer.render(scene,cam);receipt.camera[yaw]={world:cam.matrixWorld.toArray(),projection:cam.projectionMatrix.toArray()};
}
try{
 for(const [j,arm] of ['A','B','C'].entries()){
  const bytes=await(await fetch(role+'-'+arm+'.glb')).arrayBuffer(),asset=await new GLTFLoader().parseAsync(bytes,'');scene.add(asset.scene);asset.scene.updateMatrixWorld(true);
  const nodes=[];for(let n=0;n<asset.parser.json.nodes.length;n++)nodes.push(await asset.parser.getDependency('node',n));
  const selected=nodes[g.node],opposite=role==='willow'?nodes[248]:null;if(!selected.isSkinnedMesh)throw Error('actual panel is not skinned mesh');
  const mesh=[];asset.scene.traverse(o=>{if(o.isMesh)mesh.push(o)});const orig=mesh.map(m=>m.material);const base=nodes.map(o=>[o.position.clone(),o.quaternion.clone(),o.scale.clone()]);
  const mixer=new T.AnimationMixer(asset.scene);const armrec={arm,sha:await sha(bytes),meshCount:mesh.length,clips:asset.animations.map(x=>x.name),states:[]};
  const update=()=>{asset.scene.updateMatrixWorld(true);for(const m of mesh)if(m.isSkinnedMesh)m.skeleton.update()};
  const turn=(name,deg)=>{const b=nodes.find(o=>o.name===name);if(!b)throw Error('missing bone '+name);const p=b.parent.getWorldQuaternion(new T.Quaternion());const delta=new T.Quaternion().setFromAxisAngle(new T.Vector3(1,0,0),deg*Math.PI/180);b.quaternion.premultiply(p.clone().invert().multiply(delta).multiply(p));update()};
  const state=([name,clip,t])=>{
   mixer.stopAllAction();nodes.forEach((o,i)=>{o.position.copy(base[i][0]);o.quaternion.copy(base[i][1]);o.scale.copy(base[i][2])});update();
   if(clip){const c=asset.animations.find(x=>x.name===clip);if(!c)throw Error('missing clip '+clip);const a=mixer.clipAction(c).reset().setLoop(T.LoopOnce,1);a.clampWhenFinished=true;a.play();mixer.setTime(t);update()}
   if(role==='willow'&&name==='crouch'){
    for(const s of ['l','r']){turn('thigh_'+s,-25);turn('calf_'+s,50);turn('foot_'+s,-25)}
    const p=nodes.find(o=>o.name==='pelvis');const v=p.getWorldPosition(new T.Vector3()).add(new T.Vector3(0,-.075,0));p.position.copy(p.parent.worldToLocal(v));update();
   }
  }
  const world=(m,k)=>{const v=new T.Vector3();m.getVertexPosition(k,v);m.localToWorld(v);return v.toArray()};
  for(let k=0;k<4;k++){
   const sp=clipSpec[k];state(sp);const matrices=nodes.map(o=>o.matrixWorld.toArray());const sample=[g.node,...g.body].map(i=>{const m=nodes[i],n=m.geometry.getAttribute('position').count;return {node:i,v:[0,Math.floor(n/2),n-1].map(x=>[x,world(m,x)])}});
   const rec={name:sp[0],clip:sp[1],time:sp[2],worldMatrices:matrices,samples:sample};armrec.states.push(rec);
   if(k===0){for(let n=0;n<3;n++){render(j,n,s.views[n].yaw,false,mesh,selected,opposite,orig);render(j,n+3,s.views[n].yaw,true,mesh,selected,opposite,orig)}}
   else render(j,k+5,role==='pilot'?35:-35,false,mesh,selected,opposite,orig)
  }
  receipt.arms.push(armrec);scene.remove(asset.scene);
 }
 receipt.sha=receipt.arms[0].sha;window.receipt=receipt;window.capture=()=>renderer.domElement.toDataURL('image/png');document.title='READY';
}catch(e){window.captureError=String(e);document.title='ERROR';console.error(e)}
