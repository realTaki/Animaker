import {readFile,writeFile} from 'node:fs/promises';
import {createHash} from 'node:crypto';
import {ribbonAtlas} from '../../base/drawing/ribbon-atlas';
import {readDoc,addRibbonMap} from './ribbon-glb';
import {HAIR_REST_PIGMENT} from '../../reference/pilot/drawing/paint/hair';
const [mode,src,cache,out]=process.argv.slice(2),data=await readFile(src),D=readDoc(data);const primitive=(g:any)=>g.meshes[g.nodes.find((n:any)=>n.name==='Hair').mesh].primitives[0],p=primitive(D.g);
const F=Uint32Array.from(D.values(p.indices)),art=Float32Array.from(D.values(p.attributes.TEXCOORD_0)),drawing=Float32Array.from(D.values(p.attributes.__DRAWING)),n=art.length/2;
const column=new Float32Array(n),h=new Float32Array(n);
for(let i=0;i<n;i++){column[i]=drawing[4*i];h[i]=art[2*i+1];}
const max=(v:number[])=>Math.max(...v),min=(v:number[])=>Math.min(...v);
const {uv,tiles,size,padding}=ribbonAtlas(F,column,h,{size:2048,padding:7,solid:a=>[3,6,8].includes(Math.floor(art[a[0]*2]/10)%10),
 sizeFor:a=>[Math.max(16,Math.min(380,Math.ceil(max(a.map(i=>drawing[i*4+1]))*4000*1.4))), Math.max(24,Math.min(1000,Math.ceil((max(a.map(i=>h[i]))-min(a.map(i=>h[i])))*1000*1.8)))]});
const byte=(q:ArrayBufferView)=>Buffer.from(q.buffer,q.byteOffset,q.byteLength),hash=createHash('sha256').update(byte(F)).update(byte(uv)).update(byte(art)).update(byte(drawing)).update(HAIR_REST_PIGMENT).digest('hex');
if(mode==='prep'){
 const flat=tiles.filter(t=>t.solid),full=tiles.filter(t=>!t.solid);let IDs=Uint32Array.from(full.flatMap(t=>t.triangles.flatMap(i=>[F[3*i],F[3*i+1],F[3*i+2]])));
 const rects=tiles.map(t=>({origin:t.origin,width:t.width,height:t.height,flat:t.solid,art:[art[t.vertices[0]*2],art[t.vertices[0]*2+1]],drawing:[...drawing.slice(t.vertices[0]*4,t.vertices[0]*4+3)]}));
 await writeFile(cache+'.json',JSON.stringify({hash,size,padding,rects,shader:HAIR_REST_PIGMENT,uv:byte(uv).toString('base64'),art:byte(art).toString('base64'),drawing:byte(drawing).toString('base64'),indices:byte(IDs).toString('base64')}));
 console.log(hash,tiles.length,'islands;',flat.length,'constant swatches;',full.length,'uniquely painted ribbons');
}else if(mode==='attach'){
 const manifest=JSON.parse(await readFile(cache+'.manifest.json','utf8')),png=await readFile(cache+'.png');
 if(manifest.source!==hash||manifest.png!==createHash('sha256').update(png).digest('hex'))throw Error("Stale ribbon asset; rebake intrinsic pigment");
 await writeFile(out,addRibbonMap(data,primitive,uv,png,'Pilot hair — intrinsic strand pigment'));
}else throw Error('Use prep or attach');
