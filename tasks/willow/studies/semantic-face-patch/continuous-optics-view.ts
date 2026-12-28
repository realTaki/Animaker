import * as T from 'three';import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js';
const W=280,H=350,frames=[0,50,80,140,190,210],R=4;
const obs=JSON.parse(document.querySelector('#cameras')!.textContent!);const renderer=new T.WebGLRenderer({antialias:true,alpha:false,preserveDrawingBuffer:true});renderer.setPixelRatio(1);renderer.setSize(W*frames.length,H*R,false);renderer.outputColorSpace=T.SRGBColorSpace;renderer.toneMapping=T.NoToneMapping;document.body.style.margin='0';document.body.appendChild(renderer.domElement);renderer.setScissorTest(true);
const scene=new T.Scene();scene.background=new T.Color('#d2d2d0');scene.add(new T.HemisphereLight(0xfff8ee,0xb2a9a7,1.3));const key=new T.DirectionalLight(0xfff6e4,1.7);key.position.set(2,3,4);scene.add(key);const fill=new T.DirectionalLight(0xdde6ff,.9);fill.position.set(-4,2,1);scene.add(fill);
(async()=>{
 const b=Uint8Array.from(atob(document.querySelector('#base')!.textContent!.trim()),s=>s.charCodeAt(0)).buffer;const group=(await new GLTFLoader().parseAsync(b,'')).scene;scene.add(group);
 const meshes:T.Mesh[]=[],mat=new Map<T.Mesh,T.Material>();group.traverse(o=>{if((o as T.Mesh).isMesh){const m=o as T.Mesh;meshes.push(m);mat.set(m,m.material as T.Material)}}); if(![9,15].includes(meshes.length))throw Error('expected actual optics or face feature surfaces');const physical=meshes.length===9?7:11;
 const data=JSON.parse(document.querySelector('#cage')!.textContent!);const line:number[]=[];for(const p of data.slice(0,physical)){const E=new Set<string>();for(const f of p.faces)for(let i=0;i<f.length;i++){const a=f[i],b=f[(i+1)%f.length],k=[Math.min(a,b),Math.max(a,b)].join(':');if(!E.has(k)){E.add(k);line.push(...p.P[a],...p.P[b])}}}
 const g=new T.BufferGeometry();g.setAttribute('position',new T.Float32BufferAttribute(line,3));const lmat=new T.LineBasicMaterial({color:0x26384d,depthTest:true,depthWrite:false});const wire=new T.LineSegments(g,lmat);wire.renderOrder=20;scene.add(wire)
 const clayMat=new T.MeshStandardMaterial({color:0xd4c9bb,roughness:.88,side:T.FrontSide});const wireMat=new T.MeshStandardMaterial({color:0xd4c9bb,roughness:.9,side:T.DoubleSide,polygonOffset:true,polygonOffsetFactor:3,polygonOffsetUnits:3});const black=new T.MeshBasicMaterial({color:0,side:T.DoubleSide,polygonOffset:true,polygonOffsetFactor:3,polygonOffsetUnits:3});const white=new T.MeshBasicMaterial({color:0xffffff,side:T.DoubleSide});
 const h=.414,c=new T.Vector3(0,1.615,0),cam=new T.OrthographicCamera(-h*W/H/2,h*W/H/2,h/2,-h/2,.1,10);
 for(let r=0;r<R;r++){
  wire.visible=r===3;scene.background=new T.Color(r>=2?0:0xd2d2d0);lmat.color.set(0x25cbee)
  for(const [i,m] of meshes.entries()){m.visible=r===0||i<physical;m.material=r===0?mat.get(m)!:r===1?clayMat:r===2?(i===0?black:new T.MeshBasicMaterial({color:i===3||i===6?0x00afff:i===2||i===5?0xffffff:0xff7043,side:T.DoubleSide,polygonOffset:true,polygonOffsetFactor:2,polygonOffsetUnits:2})):black}
  for(let i=0;i<frames.length;i++){
   const o=obs.camera[frames[i]],a=T.MathUtils.degToRad(o.yaw),right=new T.Vector3(Math.cos(a),0,-Math.sin(a));
   const target=c.clone().addScaledVector(right,-o.shiftX*.414/350);
   cam.position.copy(target).add(new T.Vector3(Math.sin(a)*4,0,Math.cos(a)*4));cam.lookAt(target);cam.updateMatrixWorld(true);cam.updateProjectionMatrix();renderer.setViewport(i*W,(R-1-r)*H,W,H);renderer.setScissor(i*W,(R-1-r)*H,W,H);renderer.render(scene,cam)
  }
 }
 for(const m of meshes)m.visible=true;document.title='READY';
})().catch(e=>{document.title='ERROR';document.body.innerText=String(e);console.error(e)})
