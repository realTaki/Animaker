import * as T from 'three';
import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js';
const W=340,H=430, A=[90,135,180], R=4, height=.12,target=new T.Vector3(.205,1.416,-.158);
const renderer=new T.WebGLRenderer({antialias:true,preserveDrawingBuffer:true});renderer.setPixelRatio(1);renderer.setSize(W*6,H*R,false);renderer.outputColorSpace=T.SRGBColorSpace;renderer.toneMapping=T.NoToneMapping;document.body.style.margin='0';document.body.appendChild(renderer.domElement);renderer.setScissorTest(true);
const scene=new T.Scene();scene.background=new T.Color('#d2d2d0');scene.add(new T.HemisphereLight(0xfff9ed,0xb4a39a,1.5));const key=new T.DirectionalLight(0xfff7eb,1.65);key.position.set(-2,3,4);scene.add(key);const fill=new T.DirectionalLight(0xe7edff,.75);fill.position.set(4,2,0);scene.add(fill);
const load=async(id:string)=>{const data=document.querySelector('#'+id)!.textContent!.trim(),b=Uint8Array.from(atob(data),s=>s.charCodeAt(0)).buffer;return(await new GLTFLoader().parseAsync(b,'')).scene};
(async()=>{
 const head=await load('head'),grooms=[await load('baseline'),await load('groom')];scene.add(head,...grooms);scene.updateMatrixWorld(true);
 const orig=new Map<T.Mesh,T.Material>(),heads:T.Mesh[]=[],hairs:T.Mesh[][]=[[],[]],wires:T.Group[]=[new T.Group(),new T.Group()];head.traverse(o=>{if((o as any).isMesh){heads.push(o as T.Mesh);orig.set(o as T.Mesh,(o as T.Mesh).material as T.Material)}});
 for(const [j,g] of grooms.entries())g.traverse(o=>{if((o as any).isMesh){const m=o as T.Mesh;hairs[j].push(m);orig.set(m,m.material as T.Material);const l=new T.LineSegments(new T.WireframeGeometry(m.geometry),new T.LineBasicMaterial({color:0x455060,depthTest:true,depthWrite:false}));l.matrix.copy(m.matrixWorld);l.matrixAutoUpdate=false;l.renderOrder=20;wires[j].add(l);}});scene.add(...wires);
 const clay=new T.MeshStandardMaterial({color:0xe8e1d6,roughness:1,side:T.FrontSide}),skin=new T.MeshStandardMaterial({color:0xd6cbc3,roughness:1,side:T.DoubleSide});const wireClay=clay.clone();wireClay.polygonOffset=true;wireClay.polygonOffsetFactor=4;wireClay.polygonOffsetUnits=4;
 const colors=[new T.MeshStandardMaterial({color:0x4a9abf,roughness:1}),new T.MeshStandardMaterial({color:0xe8ad64,roughness:1})];
 const camera=new T.OrthographicCamera(-height*W/H/2,height*W/H/2,height/2,-height/2,.1,10);
 for(let row=0;row<R;row++)for(let j=0;j<2;j++){
  head.visible=row<3;for(const m of heads)m.material=row===0?orig.get(m)!:skin;
  for(let z=0;z<2;z++){grooms[z].visible=z===j;wires[z].visible=z===j&&row===2}
  for(const m of hairs[j]){const name=m.userData.originalName??m.name;const u=name.startsWith('U3 '),v=name.startsWith('R1 ');m.visible=row!==3||u||v;m.material=row===0?orig.get(m)!:row===2?wireClay:row===3?colors[u?0:1]:clay;}
  for(let i=0;i<A.length;i++){const a=T.MathUtils.degToRad(A[i]);camera.position.copy(target).add(new T.Vector3(Math.sin(a)*4,0,Math.cos(a)*4));camera.lookAt(target);camera.updateMatrixWorld(true);camera.updateProjectionMatrix();let x=(j*3+i)*W;renderer.setViewport(x,(R-1-row)*H,W,H);renderer.setScissor(x,(R-1-row)*H,W,H);renderer.render(scene,camera)}
 }
 document.title='READY';document.body.dataset.status='READY';console.log(JSON.stringify({arms:hairs.map(h=>({meshes:h.length,triangles:h.reduce((n,m)=>n+(m.geometry.index?.count??m.geometry.attributes.position.count)/3,0)})),angles:A,target:target.toArray(),height}))
})().catch(e=>{document.title='ERROR';document.body.dataset.status=String(e);console.error(e)});
