import * as T from 'three';
import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js';
const W=220,H=220,cols=8,rows=6;
const renderer=new T.WebGLRenderer({antialias:true,preserveDrawingBuffer:true});renderer.setPixelRatio(1);renderer.setSize(W*cols,H*rows,false);renderer.outputColorSpace=T.SRGBColorSpace;renderer.toneMapping=T.NoToneMapping;document.body.style.margin='0';document.body.appendChild(renderer.domElement);renderer.setScissorTest(true);
const scene=new T.Scene();scene.background=new T.Color('#e2e2df');scene.add(new T.HemisphereLight(0xfff9ed,0xb4a39a,1.25));const key=new T.DirectionalLight(0xfff7eb,1.6);key.position.set(-2,3,4);scene.add(key);const fill=new T.DirectionalLight(0xe7edff,.7);fill.position.set(4,2,0);scene.add(fill);
const load=async(id:string)=>{const s=document.querySelector('#'+id)!.textContent!.trim();return(await new GLTFLoader().parseAsync(Uint8Array.from(atob(s),x=>x.charCodeAt(0)).buffer,'')).scene};
(async()=>{
 const O=JSON.parse(document.querySelector('#observations')!.textContent!);const groups:Record<string,T.Group>={};
 const parts:Record<string,Record<string,T.Mesh>>={};
 for(const arm of ['A','B','C']){const m=await load(arm);groups[arm]=m;parts[arm]={};scene.add(m);m.traverse(x=>{if((x as T.Mesh).isMesh){const y=x as T.Mesh;parts[arm][y.name]=y;y.visible=false}})}
 const roster=[['A','rest',0,0],['B','rest',0,0],['C','rest',0,0],['A','rest',90,0],['B','rest',90,0],['C','rest',90,0],['A','edit',45,0],['C','edit',45,0]] as const;
 for(let r=0;r<rows;r++){const q=O.locks[r];for(let c=0;c<cols;c++){const [arm,phase,yaw,pitch]=roster[c];for(const g of Object.values(parts))for(const m of Object.values(g))m.visible=false;const m=parts[arm][q.id+'-'+phase];if(!m)throw Error('missing '+q.id+' '+arm+' '+phase);m.visible=true;
   const s=q.camera_span,t=new T.Vector3(...q.camera_center);const a=T.MathUtils.degToRad(yaw),b=T.MathUtils.degToRad(pitch);const cam=new T.OrthographicCamera(-s/2,s/2,s/2,-s/2,s*.001,s*20);cam.position.copy(t).addScaledVector(new T.Vector3(Math.sin(a)*Math.cos(b),Math.sin(b),Math.cos(a)*Math.cos(b)),s*3);cam.lookAt(t);cam.updateMatrixWorld(true);cam.updateProjectionMatrix();renderer.setViewport(c*W,(rows-r-1)*H,W,H);renderer.setScissor(c*W,(rows-r-1)*H,W,H);renderer.render(scene,cam)
 }}
 document.title='READY';document.body.dataset.status='READY';console.log(JSON.stringify({actualNodes:Object.fromEntries(Object.entries(parts).map(([k,v])=>[k,Object.keys(v).length])),roster}));
})().catch(e=>{document.title='ERROR';document.body.dataset.status=String(e);console.error(e)})
