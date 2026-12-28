import fs from 'node:fs';
import * as T from 'three';
import {GLTFExporter} from 'three/addons/exporters/GLTFExporter.js';
const D=process.argv[2]||'dist/face-semantic-study',stem=process.argv[3]||'continuous-base';
class Reader{result:any;onloadend:any;async readAsArrayBuffer(x:any){this.result=await x.arrayBuffer();this.onloadend?.()}async readAsDataURL(x:any){this.result='data:'+x.type+';base64,'+Buffer.from(await x.arrayBuffer()).toString('base64');this.onloadend?.()}};(globalThis as any).FileReader=Reader;
const parts=JSON.parse(fs.readFileSync(D+'/'+stem+'-mesh.json','utf8')),group=new T.Group();group.name='Willow original common continuous base before optic and ear cuts';
for(const p of parts){
 const geo=new T.BufferGeometry();geo.setAttribute('position',new T.Float32BufferAttribute(p.P.flat(),3));geo.setIndex(p.F.flat());geo.computeVertexNormals();geo.normalizeNormals();
 const m=new T.Mesh(geo,new T.MeshStandardMaterial({color:0xd4c9bb,roughness:.88,side:T.FrontSide}));m.name=p.name;group.add(m)
}
const glb=await new GLTFExporter().parseAsync(group,{binary:true});fs.writeFileSync(D+'/'+stem+'.glb',Buffer.from(glb as ArrayBuffer));
