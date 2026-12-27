import * as T from 'three';
import {buildAuthoredHead,authoredLowCage} from '../model/authored-head';
import {setWillowJoy,setWillowBlink,setWillowClosedSmile} from '../model/expression';
import {setWillowCalm} from '../model/calm-gaze';
import {setWillowGazeUp} from '../model/gaze-up';
import {buildHair} from '../model/hair';
import {penPass,illustratedFill} from '../../../base/drawing/illustration';
async function main(){
 const r=new T.WebGLRenderer({canvas:document.querySelector('canvas')!,antialias:true,alpha:true,preserveDrawingBuffer:true});r.setSize(720,720);r.setClearColor(0xffffff,0);
 const scene=new T.Scene(),cam=new T.OrthographicCamera(-.22,.22,.22,-.22,.01,20);
 const head=buildAuthoredHead(), hair=buildHair();head.add(hair);
 // Fixed geometry and surface fills, not an image quad.
 head.traverse(o=>{if(o instanceof T.Mesh&&o.material instanceof T.MeshStandardMaterial){const m=illustratedFill(o.material.color,o.name.includes('crown')||o.name.includes('lock')||o.name.includes('fringe')||o.name.includes('solid')?[.91,.88,.80]:[.93,.89,.88]);m.vertexColors=o.material.vertexColors;o.material=m;}});
 scene.add(new T.HemisphereLight(0xffffff,0xe6ccd0,2.0));const lamp=new T.DirectionalLight(0xffffff,1.0);lamp.position.set(2,4,3);scene.add(lamp);
 const cage=new T.Group(),cageTopology=authoredLowCage(),cageVertices=cageTopology.vertices;
 const body=new T.BufferGeometry();body.setAttribute('position',new T.Float32BufferAttribute(cageVertices.flat(),3));body.setIndex(cageTopology.faces.flatMap(f=>f.slice(1,-1).flatMap((_,i)=>[f[0],f[i+1],f[i+2]])));body.computeVertexNormals();
 const cageBody=new T.Mesh(body,new T.MeshBasicMaterial({color:0xffdec4,side:T.DoubleSide}));cage.add(cageBody);
 const segments:number[]=[],seen=new Set<string>();for(const f of cageTopology.faces)for(let i=0;i<f.length;i++){
  const a=f[i],b=f[(i+1)%f.length],key=[a,b].sort((a,b)=>a-b).join(',');if(seen.has(key))continue;seen.add(key);
  segments.push(...cageVertices[a],...cageVertices[b]);
 }
 const cageLines=new T.BufferGeometry();cageLines.setAttribute('position',new T.Float32BufferAttribute(segments,3));
 const wire=new T.LineSegments(cageLines,new T.LineBasicMaterial({color:0x51413e,depthTest:true,depthWrite:false}));cage.add(wire);
 cage.visible=false;scene.add(head,cage);const ink=penPass(r,scene,cam);ink.size(720,720);
 const cap=(yaw:number,pitch=0,withHair=false,withCage=false,joy=0,blink=0,closedSmile=0,calm=0,gaze=0)=>{if(calm&&(joy||blink))throw Error("Calm gaze combines with closed-lip smile, not Joy or Blink.");setWillowJoy(head,closedSmile?0:joy);setWillowBlink(head,blink);setWillowClosedSmile(head,closedSmile);setWillowCalm(head,calm);setWillowGazeUp(head,gaze);hair.visible=withHair;head.visible=!withCage;cage.visible=withCage;const y=yaw*Math.PI/180,p=pitch*Math.PI/180;const target=new T.Vector3(0,withHair?1.445:1.575,-.005);const span=withHair?.43:.22;cam.left=cam.bottom=-span;cam.right=cam.top=span;cam.position.copy(target).add(new T.Vector3(Math.sin(y)*Math.cos(p),Math.sin(p),Math.cos(y)*Math.cos(p)).multiplyScalar(2));cam.lookAt(target);cam.updateProjectionMatrix();ink.render();return r.domElement.toDataURL('image/png')};
 (window as any).headLab={cap};cap(0);
}
main().catch(e=>{console.error(e);throw e});
