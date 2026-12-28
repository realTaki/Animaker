import * as T from 'three';
import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js';
const W=295,H=374,A=[0,45,90,180,-90,-45],R=5;
const renderer=new T.WebGLRenderer({antialias:true,preserveDrawingBuffer:true});renderer.setPixelRatio(1);renderer.setSize(W*A.length,H*R,false);renderer.outputColorSpace=T.SRGBColorSpace;renderer.toneMapping=T.NoToneMapping;document.body.style.margin='0';document.body.appendChild(renderer.domElement);renderer.setScissorTest(true);
const scene=new T.Scene();scene.background=new T.Color('#d2d2d0');scene.add(new T.HemisphereLight(0xfff9ed,0xb4a39a,1.5));const key=new T.DirectionalLight(0xfff7eb,1.65);key.position.set(-2,3,4);scene.add(key);const fill=new T.DirectionalLight(0xe7edff,.75);fill.position.set(4,2,0);scene.add(fill);
const load=async(id:string)=>{const data=document.querySelector('#'+id)!.textContent!.trim(),b=Uint8Array.from(atob(data),s=>s.charCodeAt(0)).buffer;return(await new GLTFLoader().parseAsync(b,'')).scene};
(async()=>{
 const head=await load('head'),groom=await load('groom');scene.add(head,groom);scene.updateMatrixWorld(true);
 const heads:T.Mesh[]=[],hairs:T.Mesh[]=[],orig=new Map<T.Mesh,T.Material>(),wire=new T.Group();head.traverse(o=>{if((o as any).isMesh){heads.push(o as T.Mesh);orig.set(o as T.Mesh,(o as T.Mesh).material as T.Material)}});groom.traverse(o=>{if((o as any).isMesh){const m=o as T.Mesh;hairs.push(m);orig.set(m,m.material as T.Material);const l=new T.LineSegments(new T.WireframeGeometry(m.geometry),new T.LineBasicMaterial({color:0x455060,depthTest:true,depthWrite:false}));l.matrix.copy(m.matrixWorld);l.matrixAutoUpdate=false;l.renderOrder=20;wire.add(l);}});scene.add(wire);
 const clay=new T.MeshStandardMaterial({color:0xe8e1d6,roughness:1,side:T.FrontSide}),skin=new T.MeshStandardMaterial({color:0xd6cbc3,roughness:1,side:T.DoubleSide});const wireClay=clay.clone();wireClay.polygonOffset=true;wireClay.polygonOffsetFactor=4;wireClay.polygonOffsetUnits=4;
 const hid=new T.MeshBasicMaterial({color:0xea143b,side:T.DoubleSide});const ids=hairs.map((_,i)=>new T.MeshBasicMaterial({color:new T.Color().setHSL((i*.618)%1,.65,.5),side:T.FrontSide}));
 const facePart=/skin|pinna|helix|concha|mouth/i;
 for(let row=0;row<R;row++){
  head.visible=row===0||row===1||row===4;groom.visible=true;wire.visible=row===3;
  for(const m of heads){m.visible=row===0||row===4||facePart.test(m.name);m.material=row===0?orig.get(m)!:row===4?hid:skin}
  for(const [i,m]of hairs.entries())m.material=row===0?orig.get(m)!:row===3?wireClay:row===4?ids[i]:clay;
  const height=row<2||row===4?.460:.92, target=new T.Vector3(0,row<2||row===4?1.612:1.475,0);
  const cam=new T.OrthographicCamera(-height*W/H/2,height*W/H/2,height/2,-height/2,.1,10);
  for(let i=0;i<A.length;i++){const a=T.MathUtils.degToRad(A[i]);cam.position.copy(target).add(new T.Vector3(Math.sin(a)*4,0,Math.cos(a)*4));cam.lookAt(target);cam.updateMatrixWorld(true);cam.updateProjectionMatrix();renderer.setViewport(i*W,(R-1-row)*H,W,H);renderer.setScissor(i*W,(R-1-row)*H,W,H);renderer.render(scene,cam)}
 }
 document.body.dataset.status='READY';document.title='READY';console.log(JSON.stringify({headMeshes:heads.length,hairMeshes:hairs.length,actualHairTriangles:hairs.reduce((n,m)=>n+(m.geometry.index?.count??m.geometry.attributes.position.count)/3,0),angles:A,rows:['fixed material','clay head/hair','hair full clay','hair full wire','ID head exposure']}))
})().catch(e=>{document.title='ERROR';document.body.dataset.status=String(e);console.error(e)});
