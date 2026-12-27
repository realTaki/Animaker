import {reseatNasalInk} from '../../reference/pilot/model/nasal-rest';
import {removeWitnessInk} from '../../reference/pilot/model/oral-rest';
// The reference GLB supplies only the currently verified rig, parts and
// optics. Scalp vertices, lids/mouth control loops and skin topology come
// from the editable role JSON; they are NOT remeshed per character edit.
import * as T from 'three';
import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js';
import {GLTFExporter} from 'three/addons/exporters/GLTFExporter.js';
import {readFile,writeFile} from 'node:fs/promises';
import {bindLidSurface} from '../../base/model/lid-material';
import {pilotEditableHead} from '../../reference/pilot/model/editable-head';
class Reader {result:any;onloadend?:()=>void;readAsArrayBuffer(b:Blob){b.arrayBuffer().then(a=>{this.result=a;this.onloadend?.()})}readAsDataURL(b:Blob){b.arrayBuffer().then(a=>{this.result='data:'+b.type+';base64,'+Buffer.from(a).toString('base64');this.onloadend?.()})}}
Object.defineProperty(globalThis,'FileReader',{value:Reader,configurable:true});
const [input,out,L]=process.argv.slice(2),level=Number(L),buf=await readFile(input);const {scene,animations}=await new GLTFLoader().parseAsync(buf.buffer.slice(buf.byteOffset,buf.byteOffset+buf.byteLength),'');
const face=scene.getObjectByName('Face') as T.SkinnedMesh;if(!face)throw Error('Missing Pilot part binding');
const source=face.geometry,{skin:g,ears,vertices:v,quads}=pilotEditableHead(source,level);
reseatNasalInk(scene,g);removeWitnessInk(scene);
if(ears){face.geometry=ears;face.name='Ear assemblies';face.updateMorphTargets();}
const mesh=new T.SkinnedMesh(g,face.material);mesh.name='Face';mesh.userData.role='editable.head';mesh.frustumCulled=false;
mesh.updateMorphTargets();mesh.bind(face.skeleton,face.bindMatrix.clone());mesh.bindMode=face.bindMode;mesh.position.copy(face.position);mesh.quaternion.copy(face.quaternion);mesh.scale.copy(face.scale);face.parent!.add(mesh);if(!ears)face.removeFromParent();
// Rebinding a new head also replaces the surface that lights the lids:
 // import-time relative normal targets must remain relative on re-export.
 bindLidSurface(scene,g,mesh.material as T.Material,(i,h)=>h.getAttribute('position').getZ(i)>0&&h.getAttribute('uv').getX(i)<190);
 scene.updateMatrixWorld(true);const b=await new GLTFExporter().parseAsync(scene,{binary:true,animations});await writeFile(out,Buffer.from(b as ArrayBuffer));console.log(JSON.stringify({level,vertices:v.length,quads:quads.length,bytes:(b as ArrayBuffer).byteLength,semantic:Object.keys(g.userData.realMeshEdgeLoops)}));
