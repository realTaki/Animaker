import fs from 'node:fs';
import * as T from 'three';
import {GLTFExporter} from 'three/addons/exporters/GLTFExporter.js';
const D=process.argv[2]||'dist/face-semantic-study',stem=process.argv[3]||'continuous-eye-optics';
class Reader{result:any;onloadend:any;async readAsArrayBuffer(x:any){this.result=await x.arrayBuffer();this.onloadend?.()}async readAsDataURL(x:any){this.result='data:'+x.type+';base64,'+Buffer.from(await x.arrayBuffer()).toString('base64');this.onloadend?.()}};(globalThis as any).FileReader=Reader;
const parts=JSON.parse(fs.readFileSync(D+'/'+stem+'-mesh.json','utf8')),group=new T.Group();group.name='Willow original continuous base with physical recessed eye optics';
const materials:Record<string,T.Material>={
 skin:new T.MeshStandardMaterial({name:'Fixed warm skin',color:0xf0d2bb,roughness:.88,side:T.FrontSide}),
 lid:new T.MeshStandardMaterial({name:'Physical inner lid',color:0xe1bca7,roughness:.85,side:T.FrontSide}),
 sclera:new T.MeshStandardMaterial({name:'Optical white',color:0xf5f2ed,roughness:.75,side:T.FrontSide}),
 iris:new T.MeshBasicMaterial({name:'Original procedural iris pigment',color:0xffffff,side:T.FrontSide}),
 ink:new T.MeshBasicMaterial({name:'Fixed upper eyelash pigment',color:0x49392f,side:T.FrontSide}),
 ear:new T.MeshStandardMaterial({name:'Warm actual pinna surface',color:0xf0d2bb,roughness:.88,side:T.FrontSide}),
 mouthRim:new T.MeshStandardMaterial({name:'Restrained lip rim',color:0xe2b49f,roughness:.88,side:T.FrontSide}),
 mouth:new T.MeshBasicMaterial({name:'Recessed mouth interior',color:0x866459,side:T.FrontSide}),
 brow:new T.MeshBasicMaterial({name:'Slender eyebrow pigment',color:0x7b6855,side:T.FrontSide})
};
for(const p of parts){
 const geo=new T.BufferGeometry();geo.setAttribute('position',new T.Float32BufferAttribute(p.P.flat(),3));geo.setAttribute('normal',new T.Float32BufferAttribute(p.N.flat(),3));geo.setIndex(p.F.flat());
 if(p.UV)geo.setAttribute('uv',new T.Float32BufferAttribute(p.UV.flat(),2))
 const m=new T.Mesh(geo,materials[p.material]);m.name=p.name;group.add(m)
}
const glb=await new GLTFExporter().parseAsync(group,{binary:true});fs.writeFileSync(D+'/'+stem+'-untextured.glb',Buffer.from(glb as ArrayBuffer));
