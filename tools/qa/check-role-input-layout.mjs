import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {readFile,readdir,lstat} from 'node:fs/promises';
import {join,resolve,relative} from 'node:path';
import {fileURLToPath} from 'node:url';
const root=fileURLToPath(new URL('../../',import.meta.url));
const hash=b=>createHash('sha256').update(b).digest('hex');
const roles=['pilot','manju','willow'];
async function exists(p){try{await lstat(p);return true}catch(e){if(e.code==='ENOENT')return false;throw e}}
async function list(dir,base=dir){const items=[];for(const d of await readdir(dir,{withFileTypes:true})){const p=join(dir,d.name);assert(!d.isSymbolicLink(),'Symlink not permitted in input archive');if(d.isDirectory())items.push(...await list(p,base));else{assert(d.isFile());items.push(relative(base,p));}}return items}
assert(!await exists(join(root,'reference')),'Duplicate singular reference directory');
assert(!await exists(join(root,'inputs')),'Unexpected root role inputs');
let count=0,bytes=0;
for(const role of roles){
 const dir=join(root,'scratch',role,'inputs'),m=JSON.parse(await readFile(join(dir,'manifest.json'),'utf8'));
 assert.equal(m.role,role);assert.equal(m.archive_root,'scratch/'+role+'/inputs');assert(/^[0-9a-f]{40}$/.test(m.historical_role_commit));assert(/^[0-9a-f]{40}$/.test(m.historical_role_tree));
 const names=new Set(['README.md','manifest.json']);
 for(const a of m.assets){
  assert(typeof a.path==='string'&&!a.path.startsWith('/')&&!a.path.split('/').some(s=>s==='..'||s==='')&&!names.has(a.path));
  assert(/\.(png|jpg|webp|mp4)$/.test(a.path));names.add(a.path);const f=resolve(dir,a.path);assert(f.startsWith(dir+'/'));
  const b=await readFile(f);assert.equal(b.length,a.bytes);assert.equal(hash(b),a.sha256);if(a.path.endsWith('.mp4')){assert.equal(a.video.codec_type,'video');assert(a.transform.includes('silent')||a.transform.includes('without audio'))}count++;bytes+=b.length;
 }
 assert.deepEqual((await list(dir)).sort(),[...names].sort());console.log(role, m.assets.length,'verified media');
}
const h=join(root,'references','hjt','generated'),m=JSON.parse(await readFile(join(h,'manifest.json'),'utf8'));assert.equal(m.original_actual_source_images_in_repository,false);assert.equal(m.actual_models_or_meshes_in_repository,false);
assert.equal(m.images.length,3);
for(const a of m.images){const b=await readFile(join(h,a.path));assert.equal(hash(b),a.sha256);assert.equal(b.length,a.bytes);}
console.log('One canonical references + three role input archives:',count,'media,',bytes,'bytes;',m.images.length,'separate AI-only HJT references verified');
