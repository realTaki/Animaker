import fs from 'node:fs';
import * as T from 'three';
import {GLTFExporter} from 'three/addons/exporters/GLTFExporter.js';
const D=process.argv[2]||'dist/face-semantic-study',stem='continuous-eyes-extracted';
class Reader{result:any;onloadend:any;async readAsArrayBuffer(x:any){this.result=await x.arrayBuffer();this.onloadend?.()}async readAsDataURL(x:any){this.result='data:'+x.type+';base64,'+Buffer.from(await x.arrayBuffer()).toString('base64');this.onloadend?.()}};(globalThis as any).FileReader=Reader;
const parts=JSON.parse(fs.readFileSync(D+'/'+stem+'-mesh.json','utf8')),group=new T.Group();group.name='Willow original continuous base with two extracted conformal eye patches';
for(let i=0;i<parts.length;i++){
 const p=parts[i],geo=new T.BufferGeometry();geo.setAttribute('position',new T.Float32BufferAttribute(p.P.flat(),3));geo.setAttribute('normal',new T.Float32BufferAttribute(p.N.flat(),3));geo.setIndex(p.F.flat());
 const m=new T.Mesh(geo,new T.MeshStandardMaterial({color:i===0?0xd4c9bb:0xe4e6e7,roughness:.88,side:T.FrontSide}));m.name=p.name;group.add(m)
}
const glb=await new GLTFExporter().parseAsync(group,{binary:true});fs.writeFileSync(D+'/'+stem+'.glb',Buffer.from(glb as ArrayBuffer));
