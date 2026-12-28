import * as T from 'three';
import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js';
const cfg=JSON.parse(document.querySelector('#config')!.textContent!);
const W=cfg.camera.width,H=cfg.camera.height,S=cfg.camera.orthoHeightMetres;const center=new T.Vector3(...cfg.camera.center as [number,number,number]);
const ren=new T.WebGLRenderer({antialias:false,alpha:false,preserveDrawingBuffer:true});ren.setPixelRatio(1);ren.setSize(W,H,false);ren.outputColorSpace=T.SRGBColorSpace;ren.toneMapping=T.NoToneMapping;
const scene=new T.Scene();scene.background=new T.Color('#d2d2d0');scene.add(new T.HemisphereLight(0xfff8ee,0xb2a9a7,1.3));const key=new T.DirectionalLight(0xfff6e4,1.7);key.target.position.copy(center);scene.add(key.target,key);const fill=new T.DirectionalLight(0xdde6ff,.9);fill.position.copy(center).add(new T.Vector3(-4,2,1));scene.add(fill);
const cam=new T.OrthographicCamera(-S*W/H/2,S*W/H/2,S/2,-S/2,.1,10);
const R=T.MathUtils.degToRad;
function direction(y:number,e:number){const a=R(y),b=R(e);return new T.Vector3(Math.sin(a)*Math.cos(b),Math.sin(b),Math.cos(a)*Math.cos(b))}
function camera(v:any,q:T.Quaternion|null){let r=new T.Vector3(Math.cos(R(v.yaw)),0,-Math.sin(R(v.yaw))),p=center.clone().addScaledVector(r,-v.shiftX*S/H),d=direction(v.yaw,v.pitch),up=new T.Vector3(0,1,0);
 if(q){p.sub(center).applyQuaternion(q).add(center);d.applyQuaternion(q);up.applyQuaternion(q)}
 cam.up.copy(up);cam.position.copy(p).addScaledVector(d,4);cam.lookAt(p);cam.updateMatrixWorld(true);cam.updateProjectionMatrix();
}
const map:Record<number,number>={1:0xff0000,2:0x0000ff,3:0x00ff00,4:0x00ff00,5:0x0000ff,6:0x00ff00,7:0x00ff00,8:0x00ffff,9:0x00ffff,10:0xff00ff,11:0xff00ff,12:0xffff00,13:0xffff00,14:0xffff00,15:0xffff00};
function idMat(m:T.Material,color:number){return new T.MeshBasicMaterial({color,side:m.side,depthTest:m.depthTest,depthWrite:m.depthWrite,polygonOffset:m.polygonOffset,polygonOffsetFactor:m.polygonOffsetFactor,polygonOffsetUnits:m.polygonOffsetUnits})}
const src=Uint8Array.from(atob(document.querySelector('#a')!.textContent!.trim()),s=>s.charCodeAt(0)).buffer;
async function sha(a:ArrayBufferView){const b=new Uint8Array(a.buffer,a.byteOffset,a.byteLength);const h=await crypto.subtle.digest('SHA-256',b);return [...new Uint8Array(h)].map(x=>x.toString(16).padStart(2,'0')).join('')}
const lit=new T.Color().setRGB(...cfg.palette.litRGB.map((x:number)=>x/255),T.SRGBColorSpace),dark=new T.Color().setRGB(...cfg.palette.shadeRGB.map((x:number)=>x/255),T.SRGBColorSpace);
function material(m:T.Material) {
 const coeff=cfg.palette.roleSourceCoefficientsPx;
 return new T.ShaderMaterial({side:m.side,depthWrite:m.depthWrite,depthTest:m.depthTest,uniforms:{arm:{value:0},mode:{value:0},L:{value:new T.Vector3(0,1,0)},lit:{value:lit},dark:{value:dark},c0:{value:new T.Vector4(...coeff.slice(0,4))},c1:{value:new T.Vector3(...coeff.slice(4))}},vertexShader:`
 varying vec3 pQ; varying vec3 nQ;
 void main(){pQ=position;nQ=normal;gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);}
 `,fragmentShader:`
 varying vec3 pQ; varying vec3 nQ;
 uniform int arm; uniform int mode; uniform vec3 L; uniform vec3 lit; uniform vec3 dark; uniform vec4 c0; uniform vec3 c1;
 float logistic(float x){return 1./(1.+exp(-clamp(x,-40.,40.)));}
 void main(){
  float yp=175.-(pQ.y-1.615)/(.414/350.);
  float t=length(pQ.xz)>1.e-8?atan(pQ.x,pQ.z):0.; float a=dot(normalize(nQ),normalize(L));
  float u=c0.x+c0.y*cos(t)+c0.z*cos(2.*t)+c0.w*cos(3.*t);
  float lo=c1.x+c1.y*cos(t)+c1.z*cos(2.*t);
  float prior=logistic((yp-u)/2.4)*logistic((lo-yp)/2.4);
  float w=smoothstep(.02,.07,pQ.z)*smoothstep(100.,135.,yp)*(1.-smoothstep(305.,330.,yp));
  float sem=.10*a+.90*(L.z+1.35*L.x*sin(t)+.22*L.y-.85*prior*max(L.y,0.));
  float score=arm==0?a:mix(a,sem,w);
  vec3 c=vec3(0.);
  if(mode==2){
   bool region=pQ.z>.03&&yp>=135.&&yp<=300.;
   bool nose=abs(pQ.x)<.013&&yp>=199.&&yp<=229.&&pQ.z>.08;
   if(region){if(nose)c=pQ.x>=0.?vec3(1.,1.,0.):vec3(0.,1.,1.);else c=pQ.x>=0.?vec3(1.,0.,0.):vec3(0.,1.,0.);}
  }else if(mode==1){c=score>=.22?vec3(0.,1.,0.):vec3(1.,0.,1.);}
  else{c=mix(dark,lit,smoothstep(.20,.24,score));}
  gl_FragColor=vec4(c,1.);
  #include <colorspace_fragment>
 }
 `});
}
async function load(){
 const g=await new GLTFLoader().parseAsync(src,'');const mm=new Map<number,T.Mesh>();
 g.scene.traverse(o=>{if((o as T.Mesh).isMesh){const m=o as T.Mesh;let n=g.parser.associations.get(m)?.nodes;if(n===undefined){const a=cfg.nodeNames.find((x:any)=>x[1]===m.name||T.PropertyBinding.sanitizeNodeName(x[1])===m.name);if(a)n=a[0]}if(n===undefined||mm.has(n))throw Error('unexpected source mesh '+n);mm.set(n,m)}});
 if(mm.size!==15||!mm.has(1))throw Error('exact selected native scene wrong');const pivot=new T.Group();pivot.position.copy(center);g.scene.position.sub(center);pivot.add(g.scene);scene.add(pivot);
 const orig=new Map([...mm].map(([i,m])=>[i,m.material as T.Material]));const ids=new Map([...mm].map(([i,m])=>[i,idMat(orig.get(i)!,map[i]??0)]));const black=new Map([...mm].map(([i,m])=>[i,idMat(orig.get(i)!,0)]));const skin=material(orig.get(1)!);
 const geometry:any[]=[];for(const [n,m] of mm){const a=m.geometry;geometry.push({node:n,name:m.name,P:await sha(a.getAttribute('position').array),N:await sha(a.getAttribute('normal').array),I:await sha(a.index!.array),vertices:a.getAttribute('position').count,triangles:a.index!.count/3,otherMaterialType:m.material.type})}
 return {g,pivot,mm,orig,ids,black,skin,geometry};
}
type Asset=Awaited<ReturnType<typeof load>>;
function prepare(a:Asset,v:any,light:any,rot:string){
 const q=rot==='rest'?new T.Quaternion():new T.Quaternion().setFromEuler(new T.Euler(R(cfg.pose.rigidRotationDegrees.pitch),R(cfg.pose.rigidRotationDegrees.yaw),0,'YXZ'));
 a.pivot.quaternion.copy(q);a.pivot.updateMatrixWorld(true);
 const co=rot==='co'?q:null;camera(v,co);const ll=direction(light.yaw,light.elevation);if(co)ll.applyQuaternion(q);key.position.copy(center).addScaledVector(ll,4);key.target.updateMatrixWorld(true);key.updateMatrixWorld(true);a.skin.uniforms.L.value.copy(ll.clone().applyQuaternion(q.clone().invert()).normalize());
}
function draw(a:Asset,arm:number,mode:string){
 for(const [n,m]of a.mm){m.material=(mode==='part'?a.ids:mode==='shade'||mode==='region'?a.black:a.orig).get(n)!}
 if(['color','shade','region'].includes(mode)){a.skin.uniforms.arm.value=arm;a.skin.uniforms.mode.value=mode==='color'?0:mode==='shade'?1:2;a.mm.get(1)!.material=a.skin}
 scene.background=new T.Color(mode==='color'||mode==='stock'?0xd2d2d0:0);ren.render(scene,cam);
 return ren.domElement.toDataURL('image/png').split(',')[1]
}
function compareMaterial(a:Asset){for(const[n,m]of a.mm)if(m.material!==a.orig.get(n))return false;return true}
const sheet=document.createElement('canvas');sheet.width=1680;sheet.height=1400;document.body.appendChild(sheet);const ctx=sheet.getContext('2d')!;
const receipts:any={};
(async()=>{
 const a=await load();a.pivot.visible=true;
 const neutral=cfg.light.neutral;
 const stockRows=[];for(const f of cfg.camera.sourceDesignViews.filter((v:any)=>[0,50,190].includes(v.frame))){prepare(a,f,neutral,'rest');stockRows.push({frame:f.frame,before:draw(a,0,'stock')})}
 const cases:any[]=[];const ids:any={};const region:any={};
 function masks(key0:string,v:any,l:any,pose:string){prepare(a,v,l,pose);ids[key0]=draw(a,0,'part');region[key0]=draw(a,0,'region')}
 function pair(id:string,view:any,l:any,pose:string,idKey:string,drawTile?:[number,number]){prepare(a,view,l,pose);const z:any={id,view,light:l,pose,idKey};
  for(const k of [0,1]){const name=k===0?'A':'B';const cc=draw(a,k,'color');if(drawTile)ctx.drawImage(ren.domElement,drawTile[0]*W,(drawTile[1]+k)*H);const ss=draw(a,k,'shade');z[name]={color:cc,shade:ss}};cases.push(z)}
 for(const v of cfg.camera.sourceDesignViews){const i='source'+v.frame;masks(i,v,neutral,'rest');pair(i,v,neutral,'rest',i)}
 for(const [i,v]of cfg.camera.heldActualCameras.entries()){const k='held'+i;masks(k,v,neutral,'rest');for(const[j,l]of cfg.light.held.entries())pair(k+'_'+j,v,l,'rest',k,i<2?[j,2*i]:undefined)}
 const poses:any[]=[];for(const mode of ['rest','fixed','co']){const i='pose'+mode;masks(i,cfg.pose.camera,cfg.pose.key,mode);pair(i,cfg.pose.camera,cfg.pose.key,mode,i)}
 const sweep:any[]=[];const v=cfg.light.sweep.camera;masks('sweep',v,neutral,'rest');for(let ang=-180;ang<=180;ang+=5){const l={yaw:ang,elevation:cfg.light.sweep.elevation};prepare(a,v,l,'rest');sweep.push({yaw:ang,A:draw(a,0,'shade'),B:draw(a,1,'shade')})}
 for(const r of stockRows){const v=cfg.camera.sourceDesignViews.find((q:any)=>q.frame===r.frame);prepare(a,v,neutral,'rest');r.restored=draw(a,0,'stock')}
 const oldMat=compareMaterial(a);a.pivot.visible=false;const z=await load();z.pivot.visible=true;
 for(const r of stockRows){const v=cfg.camera.sourceDesignViews.find((q:any)=>q.frame===r.frame);prepare(z,v,neutral,'rest');r.fresh=draw(z,0,'stock')}
 receipts.geometry=a.geometry;receipts.reloadGeometry=z.geometry;receipts.originalOtherMaterialsRestored=oldMat;receipts.stockRows=stockRows;receipts.cases=cases;receipts.ownerID=ids;receipts.regions=region;receipts.sweep=sweep;
 const out=document.createElement('script');out.id='receipt';out.type='application/json';out.textContent=JSON.stringify(receipts);document.body.appendChild(out);document.body.dataset.status='ok';document.title='READY';
})().catch(e=>{document.title='ERROR';document.body.dataset.status=String(e)+(e?.stack?' '+String(e.stack):'');console.error(e)});
