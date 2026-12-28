import * as T from 'three';
import {GLTFExporter} from 'three/addons/exporters/GLTFExporter.js';
import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js';
import {readFileSync,writeFileSync} from 'node:fs';
import {createHash} from 'node:crypto';
globalThis.FileReader=class{result;onloadend;readAsArrayBuffer(blob){blob.arrayBuffer().then(b=>{this.result=b;this.onloadend?.()})}readAsDataURL(blob){blob.arrayBuffer().then(b=>{this.result='data:'+blob.type+';base64,'+Buffer.from(b).toString('base64');this.onloadend?.()})}};
const id=process.argv[2]??'G1',src=JSON.parse(readFileSync('dist/groom-'+id+'.json','utf8')),grp=new T.Group();grp.name='Willow individually authored segmented hair';
const expected={};
for(const q of src.meshes){
 const g=new T.BufferGeometry();g.setAttribute('position',new T.Float32BufferAttribute(q.P.flat(),3));g.setIndex(q.F.flat());g.setAttribute('uv',new T.Float32BufferAttribute(q.UV.flat(),2));g.setAttribute('color',new T.Float32BufferAttribute(q.C.flatMap(c=>new T.Color().setRGB(...c,T.SRGBColorSpace).toArray()),3));g.computeVertexNormals();
 const m=new T.Mesh(g,new T.MeshStandardMaterial({color:0xffffff,vertexColors:true,roughness:1,metalness:0,side:T.FrontSide}));m.name=q.name;m.userData={originalName:q.name,family:q.family,root:q.root,tip:q.tip};grp.add(m);
 expected[q.name]=[Array.from(g.attributes.position.array),Array.from(g.index.array),Array.from(g.attributes.color.array),Array.from(g.attributes.uv.array)];
}
const b=await new GLTFExporter().parseAsync(grp,{binary:true}),path='dist/willow-segmented-'+id+'.glb';writeFileSync(path,Buffer.from(b));const got=await new GLTFLoader().parseAsync(b,'');let count=0,Tct=0;
got.scene.traverse(m=>{if(!m.isMesh)return;const e=expected[m.userData.originalName??m.name];const a=[m.geometry.attributes.position.array,m.geometry.index.array,m.geometry.attributes.color.array,m.geometry.attributes.uv.array];if(!e||e.some((x,i)=>x.length!==a[i].length||x.some((v,j)=>v!==a[i][j])))throw Error('GLB array exact issue '+m.name);count++;Tct+=m.geometry.index.count/3});
if(count!==src.meshes.length)throw Error('GLB missing parts');
const rec={path,source_sha256:createHash('sha256').update(readFileSync('dist/groom-'+id+'.json')).digest('hex'),sha256:createHash('sha256').update(Buffer.from(b)).digest('hex'),bytes:b.byteLength,meshes:count,triangles:Tct,actual_GLTFLoader_P_I_C_UV_exact:true,head_separate:true};
writeFileSync('dist/readback-'+id+'.json',JSON.stringify(rec,null,2)+'\n');console.log(rec);
