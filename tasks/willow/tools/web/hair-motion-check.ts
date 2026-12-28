/** Verify actual exported armature/weights/animation, independently of the
 * procedural generator. This is a movement and attachment gate, not collision. */
import * as T from 'three';
import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js';
const raw=await readFile('dist/willow/willow-wardrobe.glb'),gltf=await new GLTFLoader().parseAsync(raw.buffer.slice(raw.byteOffset,raw.byteOffset+raw.byteLength),'');
const head=gltf.scene.getObjectByName('Head')!,motion=gltf.animations.find(x=>x.name==='Cloth turn and rest')!;
assert(head&&motion);const meshes:T.SkinnedMesh[]=[];gltf.scene.traverse(o=>{if(o instanceof T.SkinnedMesh&&/^(Long_side_curl|Back_curling_curtain|Front_cheek_lock|Front_drape_lock|Inner_layered_lock).*_solid$/.test(o.name))meshes.push(o)});
assert.equal(meshes.length,17);const mixer=new T.AnimationMixer(gltf.scene);const action=mixer.clipAction(motion);action.reset().play();
const world=new T.Vector3(),inv=new T.Matrix4();
function capture(time:number){
 mixer.setTime(time);gltf.scene.updateMatrixWorld(true);inv.copy(head.matrixWorld).invert();const out:{root:T.Vector3[],tip:T.Vector3[]}[]=[];
 for(const m of meshes){m.skeleton.update();const UV=m.geometry.attributes.uv,ids=m.geometry.attributes.skinIndex,w=m.geometry.attributes.skinWeight;const root:T.Vector3[]=[],tip:T.Vector3[]=[];let dynamic=0;
 for(let i=0;i<UV.count;i++){
  if(UV.getY(i)<.16||UV.getY(i)>.75){m.getVertexPosition(i,world);world.applyMatrix4(m.matrixWorld).applyMatrix4(inv);(UV.getY(i)<.16?root:tip).push(world.clone());}
  for(let k=0;k<4;k++)if(w.getComponent(i,k)>0&&m.skeleton.bones[ids.getComponent(i,k)].name.startsWith('hairstrand'))dynamic++;
 }
 assert(dynamic>100&&tip.length>10&&root.length>10);out.push({root,tip});}return out;
}
const times=[0,.65,.85,1.2,1.6,2.1,2.8,4.8],initial=capture(0),diff=(a:T.Vector3[],b:T.Vector3[])=>Math.max(...a.map((v,i)=>v.distanceTo(b[i])));
const per=meshes.map(m=>({name:m.name,peak:0,pinned:0,settle:0}));
let peak=0,pinned=0,after=0;for(const t of times){const a=capture(t);let root=0,tip=0;for(let i=0;i<a.length;i++){const rr=diff(a[i].root,initial[i].root),tt=diff(a[i].tip,initial[i].tip);root=Math.max(root,rr);tip=Math.max(tip,tt);per[i].pinned=Math.max(per[i].pinned,rr);per[i].peak=Math.max(per[i].peak,tt);if(t===4.8)per[i].settle=tt;}pinned=Math.max(pinned,root);peak=Math.max(peak,tip);if(t===4.8)after=tip;console.log({time:t,rootRelativeHeadMm:root*1000,tipRelativeHeadMm:tip*1000});}
assert(pinned<1e-5,'Hair roots must follow actual Head exactly');
const drapes=per.filter(p=>p.name.startsWith('Front_drape_lock'));assert.equal(drapes.length,2);for(const p of drapes){assert(p.peak>.005,'Each actual forward drape must move relative to Head');assert(p.settle<p.peak*.45,'Each forward drape must settle');console.log({frontDrape:p.name,peakMm:p.peak*1000,settleMm:p.settle*1000,pinnedMm:p.pinned*1000});}
assert(peak>.01,'A rigid head-only mesh does not pass');assert(after<peak*.45,'Hair should settle when head/body stops');const replay=capture(.85),compare=capture(.85);assert(replay.every((a,i)=>diff(a.tip,compare[i].tip)<1e-8));console.log({realHairSolids:meshes.length,peakRelativeTravelMm:peak*1000,settleMm:after*1000,pinnedRootMm:pinned*1000});
