import * as T from 'three';
import {GLTFLoader} from 'three/examples/jsm/loaders/GLTFLoader.js';
const cfg=window.CFG;const renderer=new T.WebGLRenderer({antialias:true,preserveDrawingBuffer:true});renderer.setSize(cfg.cols*cfg.tw,cfg.rows*cfg.th);renderer.setScissorTest(true);renderer.setClearColor(0xf7f4ee,1);renderer.outputColorSpace=T.SRGBColorSpace;renderer.toneMapping=T.NoToneMapping;document.body.style.margin=0;document.body.appendChild(renderer.domElement);
const loader=new GLTFLoader();
const load=buf=>new Promise((r,j)=>loader.parse(Uint8Array.from(atob(buf),c=>c.charCodeAt(0)).buffer,'',r,j));
const view=(model,tile,index)=>{
 const scene=new T.Scene();scene.add(model);scene.add(new T.HemisphereLight(0xfff8ee,0xa8a8b3,1.60));const key=new T.DirectionalLight(0xfff5e8,2.0);key.position.set(-2,3,4);scene.add(key);const fill=new T.DirectionalLight(0xe7efff,.75);fill.position.set(2,2,-3);scene.add(fill);
 const ar=cfg.tw/cfg.th,h=tile.half||.95, cam=new T.OrthographicCamera(-h*ar,h*ar,h,-h,.01,10);
 const a=tile.yaw*Math.PI/180,p=(tile.pitch||0)*Math.PI/180,target=new T.Vector3(...(tile.target||[0,.90,0]));cam.position.set(Math.sin(a)*Math.cos(p),Math.sin(p),Math.cos(a)*Math.cos(p)).multiplyScalar(3).add(target);cam.lookAt(target);
 let x=(index%cfg.cols)*cfg.tw,y=(cfg.rows-1-Math.floor(index/cfg.cols))*cfg.th;renderer.setViewport(x,y,cfg.tw,cfg.th);renderer.setScissor(x,y,cfg.tw,cfg.th);renderer.setClearColor(0xf7f4ee,1);renderer.autoClear=true;
 if(tile.look==='clay'||tile.look==='wire'){scene.overrideMaterial=new T.MeshStandardMaterial({color:0xc7bdb5,side:T.DoubleSide,roughness:.98,polygonOffset:true,polygonOffsetFactor:1,polygonOffsetUnits:1});}
 renderer.render(scene,cam);
 if(tile.look==='wire'){
  renderer.autoClear=false;scene.overrideMaterial=new T.MeshBasicMaterial({color:0x324958,wireframe:true,transparent:true,opacity:.48,depthTest:true,depthWrite:false});renderer.render(scene,cam);renderer.autoClear=true;
 }
};
const characterStats=(g)=>{
 let mesh=0,skin=0,tri=0,vertices=0,attrs={};const box=new T.Box3().setFromObject(g.scene,true);
 let samples=[];g.scene.traverse(n=>{if(n.isMesh){mesh++;skin+=n.isSkinnedMesh?1:0;tri+=(n.geometry.index?n.geometry.index.count:n.geometry.attributes.position.count)/3;vertices+=n.geometry.attributes.position.count;for(let k of Object.keys(n.geometry.attributes))attrs[k]=(attrs[k]||0)+1;if(n.isSkinnedMesh&&/head|upper|sleeve|coat/i.test(n.name))samples.push(n);}});
 const clips=g.animations.map(a=>({name:a.name,duration:a.duration,tracks:a.tracks.length}));let pose={};
 if(samples.length&&g.animations.length){const act=new T.AnimationMixer(g.scene);const clip=g.animations[0];act.clipAction(clip).play();
 const ref=new Map();const snap=()=>{g.scene.updateMatrixWorld(true);return samples.map(n=>{let k=Math.min(23,n.geometry.attributes.position.count-1);let v=new T.Vector3();n.getVertexPosition(k,v);n.localToWorld(v);return [n.name,v.toArray()]})};act.setTime(0);let a=snap();act.setTime(Math.min(1,clip.duration/2));let b=snap();act.setTime(0);pose={checked:a.length,moved:a.filter((p,i)=>new T.Vector3(...p[1]).distanceTo(new T.Vector3(...b[i][1]))>1e-6).length,maxDelta:Math.max(...a.map((p,i)=>new T.Vector3(...p[1]).distanceTo(new T.Vector3(...b[i][1]))))};}
 return {mesh,skin,tri,vertices,attributes:attrs,clips,bounds:[box.min.toArray(),box.max.toArray()],pose};
};
(async()=>{let models={},stats={};for(let [k,v]of Object.entries(cfg.assets)){models[k]=await load(v);stats[k]=characterStats(models[k]);}
 for(let i=0;i<cfg.tiles.length;i++){let t=cfg.tiles[i],g=models[t.key];if(t.time!==undefined&&g.animations.length){const mix=new T.AnimationMixer(g.scene);mix.clipAction(g.animations[0]).play();mix.setTime(t.time);g.scene.updateMatrixWorld(true);view(g.scene,t,i);mix.setTime(0);mix.stopAllAction();}else view(g.scene,t,i)}
 document.title='DONE';window.RECEIPT=stats;console.log('NATIVE_RECEIPT '+JSON.stringify(stats));
})().catch(e=>{document.title='FAILED';console.error('RENDER_FAIL '+e.stack)});
