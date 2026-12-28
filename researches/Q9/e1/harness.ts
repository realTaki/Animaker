import * as T from 'three';
import {GLTFExporter} from 'three/addons/exporters/GLTFExporter.js';
import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js';
import {buildHair,fitHairGuides} from '@animaker/scratch/willow/model/hair.ts';
import {neutralHead} from '@animaker/scratch/willow/model/head.ts';
import {cowlick,longLocks,innerLocks,fitNearRearGroom} from '@animaker/scratch/willow/profile/hair.ts';
import {willowHeadProportion} from '@animaker/scratch/willow/profile/proportions.ts';
import {sweptRibbonData} from '@animaker/base/neutral-study/swept-ribbon.mjs';
import {nurbsFromActualSections} from './nurbs_adapter';
import {performance} from 'node:perf_hooks';
import {readFileSync,writeFileSync,mkdirSync,existsSync} from 'node:fs';
import {createHash} from 'node:crypto';
const cfg=JSON.parse(readFileSync('config.json','utf8'));
const stage=process.argv[2];if(!['baseline','compare'].includes(stage))throw Error('Specify baseline or compare');
const sha=(b:any)=>createHash('sha256').update(b).digest('hex'), f32=Math.fround;
const clone=<X>(x:X):X=>JSON.parse(JSON.stringify(x)), smooth=(a:number,b:number,y:number)=>{let t=Math.max(0,Math.min(1,(y-a)/(b-a)));return t*t*(3-2*t)};
function physical(p:number[],isHair:boolean){const [x,y,z]=p,sc=willowHeadProportion.headScale,pivot=willowHeadProportion.neckPivotY,root=isHair?.40+.60*smooth(1.10,1.470,y):smooth(1.424,1.472,y),xz=1+(sc-1)*root,yg=isHair?1+(sc-1)*(willowHeadProportion.freeHairGain+(1-willowHeadProportion.freeHairGain)*smooth(1.10,1.470,y)):xz;return [f32(x*xz),f32(pivot+(y-pivot)*yg),f32(z*xz)];}
const mapRaw=(p:number[])=>fitNearRearGroom(f32(p[0]),f32(p[1]),f32(p[2])).map(f32);
const finish=(v:number[][])=>v.map(p=>physical(mapRaw(p),true));
const skin=neutralHead(2),hair=buildHair(skin);
const rawMeshes=new Map<string,T.Mesh>();
hair.traverse(o=>{if(o instanceof T.Mesh)rawMeshes.set(o.name,o);});
const baseContext:{name:string;vertices:number[][];indices:number[];color:number;isHair:boolean}[]=[];
function meshRecord(m:T.Mesh,ishair:boolean){const a=m.geometry.getAttribute('position');return {name:m.name,vertices:Array.from({length:a.count},(_,i)=>physical([a.getX(i),a.getY(i),a.getZ(i)],ishair)),indices:Array.from(m.geometry.index!.array),color:(m.material as T.MeshStandardMaterial).color.getHex(),isHair:ishair}}
const h=new T.Mesh(skin,new T.MeshStandardMaterial({color:0xe4c8b7,side:T.DoubleSide}));h.name='Actual neutral cranium';baseContext.push(meshRecord(h,false));
for(const [name,m] of rawMeshes)if(name==='Cream crown'||name==='Inner scalp curtain'||name.endsWith(' solid'))baseContext.push(meshRecord(m,true));
const locks=[cowlick,...longLocks,...innerLocks];const selected=cfg.selected.map((x:any)=>{const k=locks.filter(l=>l.name===x.name);if(k.length!==1)throw Error('Missing unambiguous actual role lock');return {...x,...k[0]};});
function edit(l:any){l=clone(l);let n=l.rails.length;
 for(let i=n-2;i<n;i++){const [a,b]=l.rails[i],c=a.map((v:number,j:number)=>(v+b[j])/2),w=(i===n-2?cfg.edit_last_rows_weights[0]:cfg.edit_last_rows_weights[1]);c[0]+=l.edit_dx_m*w;l.rails[i]=[a.map((v:number,j:number)=>c[j]+(v-(a[j]+b[j])/2)*cfg.edit_width_factor),b.map((v:number,j:number)=>c[j]+(v-(a[j]+b[j])/2)*cfg.edit_width_factor)];}
 return l;
}
function baseData(l:any){const rows=fitHairGuides(l,skin);return {d:sweptRibbonData(rows,l.normal,{depth:l.depth,samples:cfg.samples,around:cfg.around}),rowCount:rows.length};}
function direct(d:any){return {vertices:d.vertices,indices:d.indices,uv:d.uv,station:Array.from({length:d.vertices.length},(_,k)=>k<(cfg.samples+1)*cfg.around?Math.floor(k/cfg.around)/cfg.samples:k===(cfg.samples+1)*cfg.around?0:1),order:Array.from({length:cfg.around},(_,j)=>j),kind:'existing-sweep'};}
function orderedRings(p:any,op:any){
 const n=cfg.around,m=cfg.samples+1,loft=op.kind==='native-loft185',q=n+(loft?1:0);
 return Array.from({length:m},(_,i)=>Array.from({length:n},(_,j)=>p[i*q+(loft?op.order.indexOf(j):j)]));
}
function assemble(op:any,l:any,b:any){
 const v=finish(op.vertices),r=orderedRings(v,op),rawRing=orderedRings(op.vertices,op);
 return {name:l.name+' solid',kind:op.kind,vertices:v,indices:op.indices,uv:op.uv,station:op.station,orderedRings:r,rawTip:rawRing.at(-1).reduce((a:number[],p:number[])=>a.map((v,j)=>v+p[j]/cfg.around),[0,0,0]),color:l.color,isHair:true,rawAuthorRows:l.rails.length,fittedRows:b.rowCount,derivedNurbsControls:op.derivedControlPoints??0,ribbonRows:b.d.sections.length,order:op.order};
}
const ink={};for(const l of selected){ink[l.name]=[...rawMeshes].filter(([name,m])=>name.startsWith(l.name+' ')&&name.endsWith(' ink')).map(([n,m])=>meshRecord(m,true));}
const matched:any=[];
for(const l of selected){
 const b=baseData(l),g=rawMeshes.get(l.name+' solid')!.geometry,P=g.getAttribute('position'),native=Array.from({length:P.count},(_,i)=>[P.getX(i),P.getY(i),P.getZ(i)]);
 const v=b.d.vertices.map(mapRaw);const pmax=Math.max(...v.map((p,i)=>Math.hypot(...p.map((x,j)=>x-native[i][j]))));
 const exactIndex=JSON.stringify(Array.from(g.index!.array))===JSON.stringify(b.d.indices);
 if(pmax>1e-6||!exactIndex)throw Error('Baseline differs from unmodified buildHair: '+l.name+' '+pmax+' '+exactIndex);
 matched.push({name:l.name,regeneratedVertexMaxM:pmax,indexExact:exactIndex});
}
const crown=baseContext.find(x=>x.name==='Cream crown')!;const top=crown.vertices.reduce((a,b)=>b[1]>a[1]?b:a);
const anchor={crown:top,chin:physical(cfg.source_anchor_chin_raw,false),pxPerMeter:cfg.source_front_height_px/(top[1]-physical(cfg.source_anchor_chin_raw,false)[1])};
mkdirSync('out',{recursive:true});
function save(name:string,obj:any){const text=JSON.stringify(obj);writeFileSync('out/'+name,text);return sha(text);}
function getOperator(arm:string,b:any,loft:any){if(arm==='A')return direct(b.d);if(arm==='B')return nurbsFromActualSections(b.d,b.rowCount,cfg.samples,cfg.around);if(arm==='C')return loft.nativeLoft(b.d,cfg.samples,cfg.around);throw Error(arm);}
let loft:any=null,available=['A','B'];if(stage==='compare'){try{loft=await import('./loft_impl.mjs');available.push('C');}catch(e){console.warn('Optional actual r185 unavailable',e);}}
const actual:any={stage,canonical_match:matched,anchor,configSha:sha(readFileSync('config.json')),selected:selected.map(l=>({name:l.name,normal:l.normal,rawAuthorRows:l.rails.length,rails:l.rails,depth:l.depth,editDxM:l.edit_dx_m,rootU:l.root_u})),context:baseContext,ink,results:{},timings:{}};
for(const arm of stage==='baseline'?['A']:available){
 actual.results[arm]={rest:[],edit:[]};
 for(const l of selected)for(const mode of ['rest','edit']){
  const k=mode==='edit'?edit(l):l,b=baseData(k),op=getOperator(arm,b,loft);actual.results[arm][mode].push(assemble(op,k,b));
 }
}
if(stage==='compare'){
 // Refuse to continue if original baseline was not separately frozen.
 const canonical=JSON.parse(readFileSync('out/baseline.json','utf8'));
 if(JSON.stringify(canonical.results.A)!==JSON.stringify(actual.results.A))throw Error('Separate baseline geometry changed');
 // Alternating matched operator order; three warmups, eleven timed repeats per case/revision/arm.
 for(const l of selected)for(const mode of ['rest','edit']){
  const k=mode==='edit'?edit(l):l,key=l.name+'|'+mode;actual.timings[key]={};
  for(const arm of available)actual.timings[key][arm]={totalMs:[],operatorMs:[]};
  for(let r=0;r<cfg.warmups+cfg.timed_repeats;r++)for(let j=0;j<available.length;j++){
   const arm=available[(j+r)%available.length],t0=performance.now(),b=baseData(k),t1=performance.now(),op=getOperator(arm,b,loft),t2=performance.now();assemble(op,k,b);const t3=performance.now();
   if(r>=cfg.warmups){actual.timings[key][arm].totalMs.push(t3-t0);actual.timings[key][arm].operatorMs.push(t2-t1);}
  }
 }
 // Actual standard GLTFExporter/GLTFLoader roundtrip of geometry-only rest assembly.
 (globalThis as any).FileReader=class {result:any;onloadend:any;readAsArrayBuffer(blob:Blob){blob.arrayBuffer().then(b=>{this.result=b;this.onloadend?.();});}readAsDataURL(blob:Blob){blob.arrayBuffer().then(b=>{this.result='data:'+blob.type+';base64,'+Buffer.from(b).toString('base64');this.onloadend?.();});}};
 for(const arm of available)for(const mode of ['rest','edit']){
  const by=new Map(actual.results[arm][mode].map((m:any)=>[m.name,m])),root=new T.Group(),expected=new Map();
  for(const m0 of baseContext){const m:any=by.get(m0.name)||m0;const g=new T.BufferGeometry();g.setAttribute('position',new T.Float32BufferAttribute(m.vertices.flat(),3));g.setIndex(m.indices);if(m.uv)g.setAttribute('uv',new T.Float32BufferAttribute(m.uv,2));g.computeVertexNormals();const x=new T.Mesh(g,new T.MeshStandardMaterial({color:m.color,roughness:1,side:T.DoubleSide}));x.name=m.name;x.userData.originalName=m.name;root.add(x);expected.set(m.name,{positions:Array.from(g.getAttribute('position').array),indices:Array.from(g.index!.array)});}
  const buf=await new GLTFExporter().parseAsync(root,{binary:true}) as ArrayBuffer,filename='out/'+arm+'-'+mode+'.glb';writeFileSync(filename,Buffer.from(buf));const scene=(await new GLTFLoader().parseAsync(buf,'')).scene;let count=0;scene.traverse(o=>{if(!(o instanceof T.Mesh))return;const key=o.userData.originalName||o.name,e=expected.get(key);if(!e||JSON.stringify(Array.from(o.geometry.getAttribute('position').array))!==JSON.stringify(e.positions)||JSON.stringify(Array.from(o.geometry.index!.array))!==JSON.stringify(e.indices))throw Error('GLTFLoader physical triangle roundtrip mismatch '+key);count++;});if(count!==expected.size)throw Error('Roundtrip object count');(actual.roundtrip??={})[arm+'|'+mode]={sha256:sha(Buffer.from(buf)),bytes:buf.byteLength,meshes:count,exactPositionsAndIndices:true};
 }
}
const q=stage==='baseline'?'baseline.json':'comparison.json';console.log('Actual Willow',stage,'sha',save(q,actual),'canonical matches',matched,'arms',Object.keys(actual.results));
