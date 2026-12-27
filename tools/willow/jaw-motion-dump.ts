/** Actual standard loader proof of the jaw mark relative to the moving head,
 * including real expression animation and independently varied pose weight. */
import * as T from 'three';
import {readFile,writeFile,mkdir,unlink} from 'node:fs/promises';
import {createHash} from 'node:crypto';
import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js';
const asset=process.argv[2],output=process.argv[3];if(!asset||!output)throw Error('Expected actual GLB and private audit destination');
const raw=await readFile(asset),a=await new GLTFLoader().parseAsync(raw.buffer.slice(raw.byteOffset,raw.byteOffset+raw.byteLength),'');
await mkdir(output,{recursive:true});
// A prior incomplete or failed rerun must not advertise stale evidence.
try{await unlink(output+'/manifest.json')}catch(e:any){if(e.code!=='ENOENT')throw e;}
const parts:T.SkinnedMesh[]=[];a.scene.traverse(o=>{if(o instanceof T.SkinnedMesh&&['Explicit_low_polygon_head','Fixed_mandibular_ink'].includes(o.name))parts.push(o);});
if(parts.length!==2)throw Error('Missing real head and mandibular ink');
const mix=new T.AnimationMixer(a.scene),out=[];
for(const [clip,time] of [['standing',0],['greet',0],['offer',0],['Cloth turn and rest',.85],['Cloth turn and rest',1.2],['Joyful smile',1.5],['Natural blink',.44],['Closed-lip eye smile',1.5]] as const){
 mix.stopAllAction();const c=a.animations.find(x=>x.name===clip);if(!c)throw Error('Missing actual clip '+clip);
 mix.clipAction(c).reset().play();mix.setTime(time);a.scene.updateMatrixWorld(true);
 const meshes=parts.map(m=>{
  m.skeleton.update();const p=new T.Vector3(),positions:number[]=[];
  for(let i=0;i<m.geometry.attributes.position.count;i++){m.getVertexPosition(i,p).applyMatrix4(m.matrixWorld);positions.push(...p.toArray());}
  const weights=Object.fromEntries(Object.entries(m.morphTargetDictionary??{}).map(([k,v])=>[k,m.morphTargetInfluences![v]]));
  return {name:m.name,positions,indices:Array.from(m.geometry.index!.array),weights};
 });
 if(JSON.stringify(meshes[0].weights)!==JSON.stringify(meshes[1].weights))throw Error('Physical mandibular ink clip weight mismatch');
 const file=clip.replaceAll(' ','-')+'-'+time+'.json',data=JSON.stringify({clip,time,meshes});await writeFile(output+'/'+file,data);
 out.push({file,clip,time,sha256:createHash('sha256').update(data).digest('hex')});
}
await writeFile(output+'/manifest.json',JSON.stringify({assetSHA:createHash('sha256').update(raw).digest('hex'),poses:out}));
