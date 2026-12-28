/** Display-only fixed world-normal lighting comparison of actual standard
 * GLTFLoader assets. Does not modify position/index/normal, change any camera
 * per model, or pretend shader is contained in the ordinary base GLB. */
import * as T from 'three';import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js';
const W=280,H=350,frames=[0,50,80,140,190,210],portable=!!document.querySelector('#portable'),fc=document.querySelector('#fidelity'),fidelity=fc?JSON.parse(fc.textContent!):null,R=fidelity?3:portable?4:3,viewCount=fidelity?fidelity.cameras.length:frames.length;
const obs=JSON.parse(document.querySelector('#cameras')!.textContent!);const recNode=document.querySelector('#shade');const rec=recNode?JSON.parse(recNode.textContent!):null;const runner=new GLTFLoader();
const renderer=new T.WebGLRenderer({antialias:true,alpha:false,preserveDrawingBuffer:true});renderer.setPixelRatio(1);renderer.setSize(W*viewCount,H*R,false);renderer.outputColorSpace=T.SRGBColorSpace;renderer.toneMapping=T.NoToneMapping;document.body.style.margin='0';document.body.appendChild(renderer.domElement);renderer.setScissorTest(true);
const scene=new T.Scene();scene.background=new T.Color('#d2d2d0');scene.add(new T.HemisphereLight(0xfff8ee,0xb2a9a7,1.3));const key=new T.DirectionalLight(0xfff6e4,1.7);key.position.set(2,3,4);scene.add(key);const fill=new T.DirectionalLight(0xdde6ff,.9);fill.position.set(-4,2,1);scene.add(fill)
function toon(base:string,shadow:string){
 return new T.ShaderMaterial({uniforms:{lit:{value:new T.Color(base)},shade:{value:new T.Color(shadow)},axis:{value:new T.Vector3(.0,1.,.21).normalize()}},side:T.FrontSide,vertexShader:
 'varying vec3 vn;void main(){vn=normalize(mat3(modelMatrix)*normal);gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.0);}',
 fragmentShader:`varying vec3 vn;uniform vec3 lit,shade,axis;void main(){float q=dot(normalize(vn),axis);float f=smoothstep(-.34,-.17,q);vec3 col=mix(shade,lit,f); gl_FragColor=vec4(col,1.0);\n#include <colorspace_fragment>\n}`});
}
const col=(rgb:number[])=>new T.Color().setRGB(rgb[0]/255,rgb[1]/255,rgb[2]/255,T.SRGBColorSpace);
const field=rec?new T.ShaderMaterial({uniforms:{lit:{value:col(rec.colorsRGB.lit)},shade:{value:col(rec.colorsRGB.shade)},p:{value:rec.coefficientsPx}},side:T.FrontSide,
 vertexShader:'varying vec3 vW;void main(){vW=(modelMatrix*vec4(position,1.0)).xyz;gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.0);}',
 fragmentShader:`varying vec3 vW;uniform vec3 lit,shade;uniform float p[7];float sig(float x){return 1.0/(1.0+exp(-clamp(x,-40.0,40.0)));}void main(){float theta=atan(vW.x,vW.z);float y=175.0-(vW.y-1.615)/(.414/350.0);float up=p[0]+p[1]*cos(theta)+p[2]*cos(2.0*theta)+p[3]*cos(3.0*theta);float lo=p[4]+p[5]*cos(theta)+p[6]*cos(2.0*theta);float f=sig((y-up)/2.4)*sig((lo-y)/2.4);gl_FragColor=vec4(mix(lit,shade,smoothstep(.35,.65,f)),1.0);\n#include <colorspace_fragment>\n}`}):null;
const skin=toon('#f6e2cf','#d8b5a3'),lid=toon('#edcaba','#c7a093'),white=toon('#f8f5ed','#eee3d6'),mouthrim=toon('#eac7b4','#d8a697'),clay=new T.MeshStandardMaterial({color:0xd4c9bb,roughness:.88,side:T.FrontSide});
(async()=>{
 const groups:T.Group[]=[];const originals:T.Material[][]=[];const lists:T.Mesh[][]=[];
 for(const id of (portable?['old','portable']:rec?['old','old']:['old','new'])){
  const b=Uint8Array.from(atob(document.querySelector('#'+id)!.textContent!.trim()),s=>s.charCodeAt(0)).buffer;const g=(await runner.parseAsync(b,'')).scene;scene.add(g);groups.push(g)
  const l:T.Mesh[]=[];g.traverse(o=>{if((o as T.Mesh).isMesh)l.push(o as T.Mesh)});if(l.length!==15)throw Error('expected actual 15 parts');lists.push(l);originals.push(l.map(m=>m.material as T.Material))
 }
 const idWhite=new T.MeshBasicMaterial({color:0xffffff,side:T.FrontSide}),idBlack=new T.MeshBasicMaterial({color:0,side:T.FrontSide});
 const height=.414,c=new T.Vector3(0,1.615,0),cam=new T.OrthographicCamera(-height*W/H/2,height*W/H/2,height/2,-height/2,.1,10);
 for(let r=0;r<R;r++){
  const gi=fidelity?(r===0?0:1):portable?(r<2?0:1):(r===0?0:1);groups.forEach((g,i)=>g.visible=i===gi);scene.background=new T.Color(fidelity&&r===2?0:'#d2d2d0');
  lists[gi].forEach((m,i)=>{
   if(fidelity){
     m.visible=true;
     if(r===2)m.material=i===0?idWhite:idBlack;
     else if(r===0&&i===0){if(!field)throw Error('fidelity requires fixed field');m.material=field}
     else m.material=originals[gi][i];
     return;
   }
   if(portable){
     m.visible=r!==3||i<11;
     if(r===3)m.material=clay;
     else if(r===1&&i===0){if(!field)throw Error('portable proof requires source field');m.material=field}
     else m.material=originals[gi][i];
     return;
   }
   m.visible=r!==2||i<11;
   if(r===2)m.material=clay;
   else if(i===0)m.material=r===1&&field?field:skin;else if(i===7||i===8)m.material=skin;
   else if(i===1||i===4)m.material=lid;
   else if(i===2||i===5)m.material=white;
   else if(i===9)m.material=mouthrim;
   else m.material=originals[gi][i];
  })
  for(let i=0;i<viewCount;i++){
   const o=fidelity?fidelity.cameras[i]:obs.camera[frames[i]],a=T.MathUtils.degToRad(o.yaw),b=T.MathUtils.degToRad(o.pitch||0),right=new T.Vector3(Math.cos(a),0,-Math.sin(a));
   const target=c.clone().addScaledVector(right,-(o.shiftX||0)*.414/350);cam.position.copy(target).add(new T.Vector3(Math.sin(a)*Math.cos(b)*4,Math.sin(b)*4,Math.cos(a)*Math.cos(b)*4));cam.lookAt(target);cam.updateMatrixWorld(true);cam.updateProjectionMatrix();
   renderer.setViewport(i*W,(R-1-r)*H,W,H);renderer.setScissor(i*W,(R-1-r)*H,W,H);renderer.render(scene,cam);
  }
 }
 document.title='READY';
})().catch(e=>{document.title='ERROR';document.body.innerText=String(e);console.error(e)})
