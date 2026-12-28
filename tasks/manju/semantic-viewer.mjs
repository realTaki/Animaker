import * as T from 'three';
import {makeOrbitalBust,makeOrbitalGeometry,meshGeometry} from './semantic-face.mjs';
import {makeExplicitBust} from './direct-mesh.mjs';
const renderer=new T.WebGLRenderer({canvas:document.querySelector('canvas'),antialias:true,preserveDrawingBuffer:true});const scene=new T.Scene();scene.background=new T.Color('#ede8e2');scene.add(new T.AmbientLight(0xfffaf9,1.79));const sun=new T.DirectionalLight(0xfff4ec,1.55);sun.position.set(-2,4,4);scene.add(sun);const cam=new T.OrthographicCamera(-.7,.7,.7,-.7,.02,50);
const {root:orb,data}=makeOrbitalBust({withMouth:true,withEars:true}),old=makeExplicitBust('dense'),roots={old,orb};scene.add(old,orb);const wires={};
for(const kind of ['low','high']){
 const m=data[kind],gr=new T.Group(),solid=meshGeometry(m);solid.deleteAttribute('color');
 gr.add(new T.Mesh(solid,new T.MeshStandardMaterial({color:0xd9cabc,side:T.DoubleSide,roughness:1,polygonOffset:true,polygonOffsetFactor:1,polygonOffsetUnits:1})));
 const line=[],E=new Set();for(const f of m.faces)for(let i=0;i<f.length;i++){const a=f[i],b=f[(i+1)%f.length],k=a<b?a+':'+b:b+':'+a;if(E.has(k))continue;E.add(k);line.push(...m.vertices[a],...m.vertices[b])}
 const g=new T.BufferGeometry().setAttribute('position',new T.Float32BufferAttribute(line,3));gr.add(new T.LineSegments(g,new T.LineBasicMaterial({color:0x342a27,depthWrite:false,depthTest:true})));
 const loops=data[kind==='low'?'lowReport':'report'].boundaryLoops;
 const map=new Map(m.labels.map((k,i)=>[k,i]));const ids=new Set(loops.filter(q=>q.labels.some(l=>l.includes('eye')||l.includes('mouth'))).flatMap(x=>x.labels.map(k=>map.get(k))));
 const edges=[];for(const f of m.faces)for(let i=0;i<f.length;i++){const a=f[i],b=f[(i+1)%f.length];if(ids.has(a)&&ids.has(b))edges.push(...m.vertices[a],...m.vertices[b])}
 const e=new T.BufferGeometry().setAttribute('position',new T.Float32BufferAttribute(edges,3));gr.add(new T.LineSegments(e,new T.LineBasicMaterial({color:0xc03840,depthWrite:false,depthTest:true})));
 wires[kind]=gr;scene.add(gr);
}
const deg=q=>q*Math.PI/180;
function draw(kind,yaw,size=600,span=1.35,target=[0,.40,0],withoutEyes=false,pitch=0){
 if((kind==='blink'||kind==='mouth-open')&&!roots[kind]){
  roots[kind]=makeOrbitalBust({withMouth:true,withEars:true,eyeOpen:kind==='blink'?.28:1,mouthOpen:kind==='mouth-open'?2.0:1}).root;scene.add(roots[kind])
 }
 for(const [k,o] of Object.entries({...roots,...wires}))o.visible=k===kind;
 for(const r of Object.values(roots))for(const o of r.children)if(/^(left|right) (sclera|iris rim|red iris pigment|pupil|lower catchlight|upper eyeliner|fine lower lash|tapered outer wing|shorter lash spike|lower lash)$/.test(o.name))o.visible=!withoutEyes;
 for(const r of Object.values(roots))for(const o of r.children)if(o.name==='recessed oral cavity')o.visible=!withoutEyes;
 let a=deg(yaw),b=deg(pitch),at=new T.Vector3(...target);cam.position.set(5*Math.sin(a)*Math.cos(b),5*Math.sin(b),5*Math.cos(a)*Math.cos(b)).add(at);cam.lookAt(at);cam.left=-span/2;cam.right=span/2;cam.top=span/2;cam.bottom=-span/2;cam.updateProjectionMatrix();
 renderer.setSize(size,size,false);renderer.render(scene,cam);return renderer.domElement.toDataURL('image/png')
}
window.orbitalStudy={draw,report:()=>({low:data.lowReport,high:data.report,restored:data.restored})};draw('orb',0)
