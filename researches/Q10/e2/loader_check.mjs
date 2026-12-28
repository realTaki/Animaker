import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
const sha = async v => Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',v))).map(x=>x.toString(16).padStart(2,'0')).join('');
const buf=a=>a.array.buffer.slice(a.array.byteOffset,a.array.byteOffset+a.array.byteLength);
async function go(){
 const payload=JSON.parse(document.querySelector('#assets').textContent),out={};
 for(const [k,x] of Object.entries(payload)){
  const bytes=Uint8Array.from(atob(x.base64),d=>d.charCodeAt(0));
  if(await sha(bytes.buffer)!==x.sha256) throw Error('source bytes '+k);
  const gltf=await new GLTFLoader().parseAsync(bytes.buffer,''),q=[];
  gltf.scene.traverse(o=>{if(o.isMesh&&(o.name===x.name.replace(/\s/g,'_')||o.name===x.name||o.userData?.name===x.name))q.push(o)});
  if(q.length!==1)throw Error(k+' expected one native mesh found '+q.length);
  const geom=q[0].geometry;
  const z={asset_sha256:await sha(bytes.buffer),P_sha:await sha(buf(geom.attributes.position)),I_sha:await sha(buf(geom.index)),N_sha:await sha(buf(geom.attributes.normal)),vertices:geom.attributes.position.count,tris:geom.index.count/3,name:q[0].name};
  if(z.P_sha!==x.P_sha||z.I_sha!==x.I_sha||z.N_sha!==x.N_sha)throw Error('native accessor SHA mismatch '+k+JSON.stringify(z));
  out[k]=z;
 }
 document.body.dataset.receipt=JSON.stringify(out);document.body.textContent='All '+Object.keys(out).length+' actual Three.js GLBs loaded; P/I/N exact';document.title='READY';
}
go().catch(e=>{document.body.dataset.error=String(e);document.title='ERROR'});
