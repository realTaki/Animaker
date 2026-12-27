// Deliberately imports no Manju generator or model source. Only standard
// glTF bytes are loaded, morph targets and animations are driven directly.
import * as T from 'three';
import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js';
const render=new T.WebGLRenderer({canvas:document.querySelector('canvas'),antialias:true,preserveDrawingBuffer:true});
const scene=new T.Scene();scene.background=new T.Color('#ede8e2');scene.add(new T.AmbientLight(0xfffaf9,1.79));const sun=new T.DirectionalLight(0xfff4ec,1.55);sun.position.set(-2,4,4);scene.add(sun);
const cam=new T.OrthographicCamera(-1,1,1,-1,.02,50);let loaded,mixer,root;const originalMaterials=new WeakMap();
async function load(b64){
 const b=Uint8Array.from(atob(b64),c=>c.charCodeAt(0));loaded=await new GLTFLoader().parseAsync(b.buffer,'');root=loaded.scene;scene.add(root);mixer=new T.AnimationMixer(root);
 let targetMeshes=0;root.traverse(o=>{if(o.morphTargetDictionary)targetMeshes++;if(o.isMesh)originalMaterials.set(o,o.material)});
 return {targetMeshes,animations:loaded.animations.map(a=>a.name)}
}
function draw(key,yaw,size=600,span=.72,target=[0,.37,0],time=null,mode='toon'){
 if(!root)throw Error('Load actual GLB first');mixer.stopAllAction();
 root.traverse(o=>{if(!o.isMesh)return;const label=o.userData.semanticName||o.name;if(mode==='clay'){
  // Diagnostic clay mode renders the same exported head/solid eyes/cavity,
  // without its decorative ink and pigments. No geometry is recreated.
  o.visible=label==='head'||label.endsWith('sclera')||label==='recessed oral cavity';if(o.visible&&!o.userData.clayMat)o.userData.clayMat=new T.MeshStandardMaterial({color:label==='recessed oral cavity'?0x705c54:label.endsWith('sclera')?0xe3d6c6:0xd9c8b7,roughness:.93,side:T.DoubleSide});if(o.visible)o.material=o.userData.clayMat;
 }else{o.visible=true;o.material=originalMaterials.get(o)}});
 root.traverse(o=>{if(o.morphTargetDictionary){o.morphTargetInfluences.fill(0);if(key!=='neutral'&&o.morphTargetDictionary[key]!==undefined)o.morphTargetInfluences[o.morphTargetDictionary[key]]=1}});
 if(time!==null){const clip=loaded.animations.find(c=>c.name===key);if(!clip)throw Error('Invalid animation clip');mixer.clipAction(clip).reset().play();mixer.setTime(time)}
 const a=yaw*Math.PI/180,at=new T.Vector3(...target);cam.position.set(5*Math.sin(a),0,5*Math.cos(a)).add(at);cam.lookAt(at);cam.left=-span/2;cam.right=span/2;cam.top=span/2;cam.bottom=-span/2;cam.updateProjectionMatrix();render.setSize(size,size,false);render.render(scene,cam);return render.domElement.toDataURL('image/png')
}
window.morphStudy={load,draw};
