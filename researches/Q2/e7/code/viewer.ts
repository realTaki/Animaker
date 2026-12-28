import * as T from 'three';
import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js';
const W=280,H=350;
const cfg=JSON.parse(document.querySelector('#config')!.textContent!);
const read=(id:string)=>Uint8Array.from(atob(document.querySelector(id)!.textContent!.trim()),s=>s.charCodeAt(0)).buffer;
const ren=new T.WebGLRenderer({antialias:false,alpha:false,preserveDrawingBuffer:true});ren.setPixelRatio(1);ren.setSize(W,H,false);ren.outputColorSpace=T.SRGBColorSpace;ren.toneMapping=T.NoToneMapping;
const scene=new T.Scene();scene.background=new T.Color('#d2d2d0');scene.add(new T.HemisphereLight(0xfff8ee,0xb2a9a7,1.3));const key=new T.DirectionalLight(0xfff6e4,1.7);key.position.set(2,3,4);scene.add(key);const fill=new T.DirectionalLight(0xdde6ff,.9);fill.position.set(-4,2,1);scene.add(fill);
const side=.414;const cam=new T.OrthographicCamera(-side*W/H/2,side*W/H/2,side/2,-side/2,.1,10);
function camera(o:any){const a=T.MathUtils.degToRad(o.yaw),r=new T.Vector3(Math.cos(a),0,-Math.sin(a));const c=new T.Vector3(0,1.615,0).addScaledVector(r,-o.shiftX*side/H);cam.position.copy(c).add(new T.Vector3(Math.sin(a)*4,0,Math.cos(a)*4));cam.lookAt(c);cam.updateMatrixWorld(true);cam.updateProjectionMatrix()}
const selected=new Set(cfg.headNodes),near=new Set(cfg.nearNodes),painting=new Set(cfg.paintNodes),white=333;
const labels:Record<number,number>={333:0x00ff00,334:0x0000ff,335:0x0000ff,336:0x0000ff,337:0x0000ff,338:0x0000ff,339:0xff0000,340:0xff0000,323:0xffff00,324:0xffff00,325:0xffff00};
function samematerial(m:T.Material,color:number){const o=new T.MeshBasicMaterial({color,side:m.side,depthTest:m.depthTest,depthWrite:m.depthWrite,polygonOffset:m.polygonOffset,polygonOffsetFactor:m.polygonOffsetFactor,polygonOffsetUnits:m.polygonOffsetUnits});return o}
function shaderPaint(mat:T.Material,tex:T.Texture,vis:number,id:boolean){
 const m=mat.clone();const u={map:{value:tex},fade:{value:vis}};
 m.onBeforeCompile=(s)=>{s.uniforms.paintMapQ=u.map;s.uniforms.paintFadeQ=u.fade;s.fragmentShader='uniform sampler2D paintMapQ; uniform float paintFadeQ;\n'+s.fragmentShader;s.fragmentShader=s.fragmentShader.replace('#include <tonemapping_fragment>',`vec4 ppQ=texture2D(paintMapQ,gl_FragCoord.xy/vec2(280.,350.)); gl_FragColor.rgb=mix(gl_FragColor.rgb,ppQ.rgb,ppQ.a*paintFadeQ);\n#include <tonemapping_fragment>`)};
 m.customProgramCacheKey=()=>id?'Q2e7-paint-id':'Q2e7-paint-color';return {m,u};
}
async function load(id:string){
 const g=await new GLTFLoader().parseAsync(read(id),'');const mm=new Map<number,T.Mesh>();
 g.scene.traverse(o=>{if((o as T.Mesh).isMesh){const m=o as T.Mesh;let n=g.parser.associations.get(m)?.nodes;if(n===undefined){const a=cfg.nodeNames.find((x:any)=>x[1]===m.name||T.PropertyBinding.sanitizeNodeName(x[1])===m.name);if(a)n=a[0]}m.visible=n!==undefined&&selected.has(n);if(m.visible){if(mm.has(n!))throw Error('duplicate native mesh '+n);mm.set(n!,m)}}});
 for(const i of selected)if(!mm.has(i as number))throw Error('missing selected native mesh '+i+' actual '+[...mm.keys()]);
 g.scene.updateMatrixWorld(true);scene.add(g.scene);g.scene.visible=false;
 const orig=new Map([...mm].map(([i,m])=>[i,m.material as T.Material]));const ids=new Map([...mm].map(([i,m])=>[i,samematerial(orig.get(i)!,labels[i]??0)]));
 const mixer=new T.AnimationMixer(g.scene);const blink=g.animations.find(a=>a.name==='Natural blink');if(!blink)throw Error('Missing native blink');
 const defaults=new Map([...mm].map(([i,m])=>[i,m.morphTargetInfluences?.slice()??[]]));
 return {g,mm,orig,ids,mixer,blink,defaults,painter:null as any,active:null as T.AnimationAction|null};
}
type Asset=Awaited<ReturnType<typeof load>>;
function reset(a:Asset){if(a.active){a.active.stop();a.active=null}for(const [i,m] of a.mm){const x=a.defaults.get(i)!;if(m.morphTargetInfluences)m.morphTargetInfluences.set? (m.morphTargetInfluences as any).set(x):x.forEach((v,k)=>m.morphTargetInfluences![k]=v);m.visible=true;m.material=a.orig.get(i)!}a.g.scene.updateMatrixWorld(true)}
function nativePose(a:Asset,t:number|null,driver:any){reset(a);if(t!==null){let act=a.mixer.clipAction(a.blink);act.reset();act.setLoop(T.LoopOnce,1);act.clampWhenFinished=true;act.play();a.active=act;a.mixer.setTime(t)}
 if(driver){for(const m of a.mm.values())if(m.morphTargetDictionary){driver.forEach((v:number,k:number)=>{const i=m.morphTargetDictionary!['Q2e7Yaw'+k];if(i!==undefined)m.morphTargetInfluences![i]=v})}}
 a.g.scene.updateMatrixWorld(true);
 const m=a.mm.get(322)!;const ix=m.morphTargetDictionary?.Blink;return ix===undefined?0:m.morphTargetInfluences![ix];
}
function makePaintTexture(b64:string,id:boolean){return new Promise<T.Texture>((ok,bad)=>{const im=new Image();im.onload=()=>{const t=new T.Texture(im);t.colorSpace=id?T.NoColorSpace:T.SRGBColorSpace;t.minFilter=T.NearestFilter;t.magFilter=T.NearestFilter;t.generateMipmaps=false;t.needsUpdate=true;ok(t)};im.onerror=bad;im.src='data:image/png;base64,'+b64})}
function weights(y:number){const a=cfg.knots;const w=[0,0,0];if(y<=a[0])w[0]=1;else if(y>=a[2])w[2]=1;else{const j=y<a[1]?0:1;let x=(y-a[j])/(a[j+1]-a[j]);x=x*x*(3-2*x);w[j]=1-x;w[j+1]=x}return w}
const paints=new Map<string,{color:T.Texture;id:T.Texture}>();
async function addPaint(k:string){if(paints.has(k))return paints.get(k)!;const rec=cfg.paint[k];if(!rec)throw Error('Missing frozen painted frame '+k);const p={color:await makePaintTexture(rec.color,false),id:await makePaintTexture(rec.id,true)};paints.set(k,p);return p}
const labelPix=(x:Uint8Array,o:number)=>x[o]>200&&x[o+1]>200&&x[o+2]<20?4:x[o]>200&&x[o+1]<20&&x[o+2]<20?1:x[o+1]>200&&x[o]<20&&x[o+2]<20?2:x[o+2]>200&&x[o]<20&&x[o+1]<20?3:0;
function maskRead(){const gl=ren.getContext();const raw=new Uint8Array(W*H*4);gl.readPixels(0,0,W,H,gl.RGBA,gl.UNSIGNED_BYTE,raw);const b=new Uint8Array(W*H);let n=0,sx=0,sy=0;const counts=[0,0,0,0,0];for(let j=0;j<H;j++)for(let i=0;i<W;i++){let k=j*W+i;const q=labelPix(raw,((H-1-j)*W+i)*4);b[k]=q;counts[q]++;if(q>0&&q<4){n++;sx+=i;sy+=j}}return {b,n,cx:n?sx/n:null,cy:n?sy/n:null,counts}}
let A:Asset,C:Asset|null=null;let B:Asset|null=null;
const sheet=document.createElement('canvas');let ctx:CanvasRenderingContext2D;
function select(a:Asset){for(const x of [A,B,C])if(x)x.g.scene.visible=x===a}
function actualMaterials(a:Asset,id:boolean){for(const [i,m] of a.mm)m.material=(id?a.ids:a.orig).get(i)!;scene.background=new T.Color(id?0:0xd2d2d0)}
function bmaterials(a:Asset,tex:T.Texture,id:boolean,blink:number){
 actualMaterials(a,id);const h=a.mm.get(322)!,w=a.mm.get(white)!;
 if(!a.painter){const hc=shaderPaint(a.orig.get(322)!,tex,1,false),wc=shaderPaint(a.orig.get(322)!,tex,1,false),hi=shaderPaint(a.ids.get(322)!,tex,1,true),wi=shaderPaint(a.ids.get(322)!,tex,1,true);a.painter={hc,wc,hi,wi};}
 const hh=id?a.painter.hi:a.painter.hc,ww=id?a.painter.wi:a.painter.wc;for(const t of [hh,ww]){t.u.map.value=tex;t.u.fade.value=1-blink}
 // use the exact real native head and its actual white carrier; other original near components hidden
 h.material=hh.m;w.material=ww.m;
 for(const n of painting as Set<number>)if(n!==white){const m=a.mm.get(n)!;m.visible=false;}
 // Use existing native closed lid at blink, with simple continuous opacity. Independent painted eye closure is explicit.
 for(const n of [339,340]){const m=a.mm.get(n)!;m.visible=blink>0;const base=(id?a.ids:a.orig).get(n)!;if(!a.painter['blink'+n+(id?'id':'c')]){const mm=base.clone();mm.transparent=true;mm.depthWrite=false;a.painter['blink'+n+(id?'id':'c')]=mm}const bm=a.painter['blink'+n+(id?'id':'c')];bm.opacity=blink;m.material=bm}
}
async function render(arm:string,camrow:any,t:number|null,id:boolean,x?:number,y?:number){
 const a=arm==='C'||arm==='D'?C!:arm==='B'?B!:A;select(a);camera(camrow);const b=nativePose(a,t,arm==='C'?weights(camrow.yaw):null);
 if(arm==='B'){const tex=await addPaint(camrow.paintKey);bmaterials(a,id?tex.id:tex.color,id,b)}
 else actualMaterials(a,id);
 ren.render(scene,cam);
 if(x!==undefined&&y!==undefined)ctx.drawImage(ren.domElement,x,y);
 return id?maskRead():null;
}
function err(a:Uint8Array,b:Uint8Array){let count=0,mouth=0;for(let i=0;i<a.length;i++){if(a[i]!==b[i])count++;if((a[i]===4)!==(b[i]===4))mouth++}return {count,mouth}}
function jump(a:any,b:any){let d=0,u=0;for(let i=0;i<a.b.length;i++){const aa=a.b[i]>0&&a.b[i]<4,bb=b.b[i]>0&&b.b[i]<4;if(aa||bb)u++;if(aa!==bb)d++}return {fraction:u?d/u:0,centroid:a.n&&b.n?Math.hypot(a.cx-b.cx,a.cy-b.cy):null,disappear:!!a.n!==!!b.n}}
function colorRead(){const gl=ren.getContext(),z=new Uint8Array(W*H*4);gl.readPixels(0,0,W,H,gl.RGBA,gl.UNSIGNED_BYTE,z);return z}
function colorDelta(a:Uint8Array,b:Uint8Array){let n=0,max=0;for(let i=0;i<a.length;i++){const d=Math.abs(a[i]-b[i]);if(d)n++;if(d>max)max=d}return {channels:n,max}}
(async()=>{
 A=await load('#a');const mode=cfg.mode;let receipt:any={mode,sourceActions:A.g.animations.map(a=>a.name),actualSelectedNodes:[...A.mm].map(([i,m])=>({node:i,name:m.name,vertices:m.geometry.getAttribute('position').count,triangles:m.geometry.index!.count/3,morphs:m.morphTargetDictionary??{}}))};
 if(mode==='train'){
  sheet.width=W*cfg.views.length;sheet.height=H*2;ctx=sheet.getContext('2d')!;document.body.appendChild(sheet);
  for(const [i,o] of cfg.views.entries()){await render('A',o,null,false,W*i,0);await render('A',o,null,true,W*i,H)}
 }else{
  C=await load('#c');B=await load('#a');receipt.candidateActions=C.g.animations.map(a=>a.name);receipt.candidateSelectedNodes=[...C.mm].map(([i,m])=>({node:i,morphs:m.morphTargetDictionary??{}}));
  const isBlink=mode==='blink',views=isBlink?cfg.blinkTimes.map((t:number)=>({...cfg.blinkCam,t})):cfg.views;
  sheet.width=W*views.length;sheet.height=H*6;ctx=sheet.getContext('2d')!;document.body.appendChild(sheet);receipt.rows=[];
  for(const [i,o] of views.entries()){
   const t=isBlink?o.t:null;
   await render('A',o,t,false,W*i,0);const aRGB=colorRead();const a=(await render('A',o,t,true,W*i,H))!;
   await render('B',o,t,false,W*i,2*H);const b=(await render('B',o,t,true,W*i,3*H))!;
   await render('C',o,t,false,W*i,4*H);const c=(await render('C',o,t,true,W*i,5*H))!;
   await render('D',o,t,false);const dc=colorDelta(aRGB,colorRead());const d=(await render('D',o,t,true))!;
   receipt.rows.push({frame:o.frame,t,yaw:o.yaw,A:a.counts,B:b.counts,C:c.counts,defaultColor:dc,defaultId:err(a.b,d.b),mouthB:err(a.b,b.b).mouth,mouthC:err(a.b,c.b).mouth});
  }
  if(!isBlink){
   receipt.sweep=[];let prev:any={};for(const o of cfg.sweep){let row:any={yaw:o.yaw};for(const arm of ['A','B','C']){const m=(await render(arm,o,null,true))!;row[arm]={counts:m.counts,centroid:[m.cx,m.cy],jump:prev[arm]?jump(prev[arm],m):null};prev[arm]=m}receipt.sweep.push(row)}
  }else{const o=views[0],z=views[views.length-1];receipt.reopen={};for(const arm of ['A','C']){const q=(await render(arm,o,o.t,true))!;const end=(await render(arm,z,z.t,true))!;receipt.reopen[arm]=err(q.b,end.b)}}
 }
 const s=document.createElement('script');s.id='receipt';s.type='application/json';s.textContent=JSON.stringify(receipt);document.body.appendChild(s);document.body.dataset.status='ok';document.title='READY';
})().catch(e=>{document.title='ERROR';document.body.dataset.status=String(e)+(e?.stack?' '+String(e.stack):'');console.error(e)});
