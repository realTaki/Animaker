import * as T from 'three';
import {makeWillow} from '../../scratch/willow/model/character';
import {willow} from '../../scratch/willow/profile/wardrobe';
import {illustratedFill,penPass} from '../../scratch/willow/preview/ink';
import {wardrobePoser} from '../../scratch/willow/pose/poser';
async function main(){
 const canvas=document.querySelector('canvas')!,r=new T.WebGLRenderer({canvas,antialias:true,alpha:true,preserveDrawingBuffer:true});r.setSize(720,900);r.setClearColor(0xffffff,0);
 const scene=new T.Scene(),cam=new T.OrthographicCamera(-.8,.8,1,-1,.01,20);const groups:T.Object3D[]=[];
 for(const s of [1,1.18,1.24]){
  const {root,rig}=await makeWillow(willow,true,s);wardrobePoser(rig)('standing');
  root.traverse(o=>{if(o instanceof T.SkinnedMesh&&!(o.material instanceof T.MeshBasicMaterial)){o.material=illustratedFill((o.material as T.MeshStandardMaterial).color,o.name,(o.material as T.MeshStandardMaterial).vertexColors);}});scene.add(root);root.visible=false;groups.push(root);
 }
 const pp=penPass(r,scene,cam);pp.size(720,900);
 function cap(i:number,a:number){groups.forEach((g,j)=>g.visible=i===j);const rad=a*Math.PI/180;cam.position.set(3*Math.sin(rad),.91,3*Math.cos(rad));cam.lookAt(0,.91,0);cam.updateProjectionMatrix();pp.render();return canvas.toDataURL();}
 (window as any).proportionLab={cap};cap(0,0);
}
main().catch(e=>{console.error(e);throw e});
