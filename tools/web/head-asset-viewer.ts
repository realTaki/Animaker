import * as T from 'three';
import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js';
import {illustratedFill,penPass} from '../../scratch/willow/preview/ink';
/** A separate standard GLTFLoader path. No procedural character builder
 * imported. The optional illustration pass changes materials only. */
async function main(){
 const bytes=Uint8Array.from(atob((window as any).assetBytes),c=>c.charCodeAt(0));delete (window as any).assetBytes;
 const gltf=await new GLTFLoader().parseAsync(bytes.buffer,'');
 const scene=new T.Scene();scene.add(gltf.scene);
 const r=new T.WebGLRenderer({canvas:document.querySelector('canvas')!,alpha:true,antialias:true,preserveDrawingBuffer:true});r.setSize(900,900);r.setClearColor(0xffffff,0);
 const cam=new T.OrthographicCamera(-.94,.94,.94,-.94,.01,20);
 const light=new T.HemisphereLight(0xffffff,0xc1b2a4,1.7);scene.add(light);const key=new T.DirectionalLight(0xffffff,2);key.position.set(-2,4,4);scene.add(key);
 const meshes:T.SkinnedMesh[]=[];gltf.scene.traverse(o=>{if(o instanceof T.SkinnedMesh)meshes.push(o);});
 const skin=(n:string)=>/Explicit low polygon head|Auricle|Inner ear|White of eye|Iris (dark|blue|upper)|Pupil|Upper specular|Lower eye light|Lower iris|Physical eyelid|Swept outer eyeliner|Upper lid fold|Outer lash|Warm eyebrow|Small smiling mouth|Mouth inner lip|Mouth pink cavity|Mouth upper tooth band|Tiny nose shade|Fixed mandibular ink/.test(n);
 const hair=(n:string)=>/Cream crown|scalp curtain|Inner layered lock|Back curling curtain|Long side curl|Front cheek lock|Front drape lock|fringe|temple rim|cowlick/i.test(n);
 const roles=meshes.map(m=>{const name=m.name.replaceAll('_',' ');return {mesh:m,name,head:skin(name),hair:hair(name),original:m.material,ink:(m.material instanceof T.MeshBasicMaterial?m.material:illustratedFill((m.material as T.MeshStandardMaterial).color,name,(m.material as T.MeshStandardMaterial).vertexColors))}});
 const actualHairSolids=roles.filter(a=>a.name==='Cream crown'||a.name==='Inner scalp curtain'||a.name.endsWith(' solid'));
 if(roles.filter(x=>x.head).length<24||actualHairSolids.length!==20||actualHairSolids.some(x=>!x.hair))throw Error('Missing exported independent head/optics or physical coiffure in review modes');
 const mixer=new T.AnimationMixer(gltf.scene),pp=penPass(r,scene,cam);pp.size(900,900);
 function capture(mode:'bare'|'hair'|'full'|'portrait',yaw:number,pose='standing',t=0,drawn=true,headReferenceScale=1,joy:number|null=null,blink:number|null=null,closedSmile:number|null=null){
   mixer.stopAllAction();const clip=gltf.animations.find(a=>a.name===pose);if(!clip)throw Error('Missing imported animation '+pose);
   mixer.clipAction(clip).reset().play();mixer.setTime(t);gltf.scene.traverse(o=>{
    if(!(o instanceof T.Mesh)||!o.morphTargetDictionary)return;
    if('Joy' in o.morphTargetDictionary&&(joy!==null||!['Joyful smile','Eyes closed smile'].includes(pose)))o.morphTargetInfluences![o.morphTargetDictionary.Joy]=joy??0;
    if('Blink' in o.morphTargetDictionary&&(blink!==null||!['Natural blink','Eyes closed smile','Closed-lip eye smile'].includes(pose)))o.morphTargetInfluences![o.morphTargetDictionary.Blink]=blink??0;
    if('ClosedSmile' in o.morphTargetDictionary&&(closedSmile!==null||!['Closed-lip smile','Closed-lip eye smile'].includes(pose)))o.morphTargetInfluences![o.morphTargetDictionary.ClosedSmile]=closedSmile??0;
   });
   gltf.scene.updateMatrixWorld(true);
   for(const a of roles){a.mesh.visible=mode==='full'||a.head||((mode==='hair'||mode==='portrait')&&a.hair);a.mesh.material=drawn?a.ink:a.original;}
   let y=mode==='full'?.91:mode==='hair'?1.381:mode==='portrait'?1.635:1.575,span=mode==='full'?1.03:mode==='hair'?.55:mode==='portrait'?.235:.22;
   // An explicit shape-only reference camera may use the independently
   // chosen whole-head physical scale. Full body and standard asset are not
   // normalized: label the resulting head-match view separately.
   if(mode==='bare'&&headReferenceScale!==1){y=1.446+(y-1.446)*headReferenceScale;span*=headReferenceScale;}
   cam.left=cam.bottom=-span;cam.right=cam.top=span;cam.position.set(Math.sin(yaw*Math.PI/180)*3,y,Math.cos(yaw*Math.PI/180)*3);cam.lookAt(0,y,0);cam.updateProjectionMatrix();
   if(drawn)pp.render();else r.render(scene,cam);return r.domElement.toDataURL('image/png');
 }
 Object.assign(window,{assetReview:{capture,meshes:meshes.length,head:roles.filter(x=>x.head).length,hair:roles.filter(x=>x.hair).length,physicalHairSolids:actualHairSolids.length,clips:gltf.animations.map(a=>a.name)}});
 capture('full',0);
}
main().catch(e=>{console.error(e);throw e});
