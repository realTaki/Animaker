/** Actual fixed physical aperture depth diagnostic. Old pigment-only
 * brow/lash layers hidden for BOTH ordinary GLB renders. No hidden fix. */
import * as T from 'three';import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js';
const W=280,H=350,F=[0,50,80,140,190,210],R=4;
const obs=JSON.parse(document.querySelector('#cameras')!.textContent!);const renderer=new T.WebGLRenderer({antialias:true,alpha:false,preserveDrawingBuffer:true});renderer.setPixelRatio(1);renderer.setSize(W*F.length,H*R,false);renderer.outputColorSpace=T.SRGBColorSpace;renderer.toneMapping=T.NoToneMapping;document.body.style.margin='0';document.body.appendChild(renderer.domElement);renderer.setScissorTest(true);
const scene=new T.Scene();scene.background=new T.Color('#d2d2d0');scene.add(new T.HemisphereLight(0xfff8ee,0xb2a9a7,1.3));const key=new T.DirectionalLight(0xfff6e4,1.7);key.position.set(2,3,4);scene.add(key);const fill=new T.DirectionalLight(0xdde6ff,.9);fill.position.set(-4,2,1);scene.add(fill);
(async()=>{
 const groups:T.Group[]=[],lists:T.Mesh[][]=[],materials:T.Material[][]=[];
 for(const id of ['old','new']){
  const b=Uint8Array.from(atob(document.querySelector('#'+id)!.textContent!.trim()),s=>s.charCodeAt(0)).buffer;const g=(await new GLTFLoader().parseAsync(b,'')).scene;scene.add(g);groups.push(g);
  const l:T.Mesh[]=[];g.traverse(o=>{if((o as T.Mesh).isMesh)l.push(o as T.Mesh)});if(l.length<11)throw Error('expected actual physical carrier pieces');lists.push(l);materials.push(l.map(m=>m.material as T.Material))
 }
 const h=.414,c=new T.Vector3(0,1.615,0),cam=new T.OrthographicCamera(-h*W/H/2,h*W/H/2,h/2,-h/2,.1,10);
 const clay=new T.MeshStandardMaterial({color:0xd4c9bb,roughness:.88,side:T.FrontSide});
 for(let r=0;r<R;r++){
  const i=r%2;groups.forEach((g,j)=>g.visible=i===j);
  lists[i].forEach((m,j)=>{m.visible=j<11;m.material=r<2?materials[i][j]:clay});
  for(let j=0;j<F.length;j++){
   const o=obs.camera[F[j]],a=T.MathUtils.degToRad(o.yaw),right=new T.Vector3(Math.cos(a),0,-Math.sin(a));
   const target=c.clone().addScaledVector(right,-o.shiftX*.414/350);
   cam.position.copy(target).add(new T.Vector3(Math.sin(a)*4,0,Math.cos(a)*4));cam.lookAt(target);cam.updateMatrixWorld(true);cam.updateProjectionMatrix();
   renderer.setViewport(j*W,(R-1-r)*H,W,H);renderer.setScissor(j*W,(R-1-r)*H,W,H);renderer.render(scene,cam)
  }
 }
 document.title='READY';
})().catch(e=>{document.title='ERROR';document.body.innerText=String(e);console.error(e)})
