import {mkdir,readFile,writeFile,mkdtemp,rename,rm,stat} from 'node:fs/promises';
import {basename,dirname,join,resolve} from 'node:path';
import {fileURLToPath} from 'node:url';import {spawnSync} from 'node:child_process';import {createHash,webcrypto} from 'node:crypto';import {build} from 'esbuild';
import {MANJU_CURRENT_PROFILE as profile} from '../../current-profile.mjs';import {readVerifiedCurrent} from './verify-current-portable.mjs';
const root=fileURLToPath(new URL('../../../../',import.meta.url));globalThis.self=globalThis;globalThis.crypto??=webcrypto;
const mode=process.argv[2],arg=process.argv[3];if(!['build','export','audit'].includes(mode)||process.argv.length>4)throw Error('Usage: current.mjs build|export|audit [output directory]');
const target=resolve(process.cwd(),arg??(mode==='build'?'dist/manju':mode==='audit'?'dist/manju/current-audit':'dist/manju/current'));
const run=(file,args)=>{const r=spawnSync(process.execPath,[join(root,file),...args],{cwd:root,stdio:'inherit'});if(r.error)throw r.error;if(r.status!==0)throw Error(file+' failed: '+r.status)};
const exists=async p=>{try{await stat(p);return true}catch(e){if(e.code==='ENOENT')return false;throw e}};
const digest=b=>createHash('sha256').update(b).digest('hex');
// Keep previously generated differing results under a checksum-named backup
// rather than overwriting old evidence. The current destination is always the
// one canonical new output; verified historical inputs remain separate.
async function publishFile(from,to){
 await mkdir(dirname(to),{recursive:true});if(await exists(to)){
  const incoming=await readFile(from),prior=await readFile(to);if(incoming.equals(prior)){await rm(from);return}
  const backup=join(dirname(to),'previous-generated',basename(to)+'.'+digest(prior).slice(0,16));await mkdir(dirname(backup),{recursive:true});if(await exists(backup)){const b=await readFile(backup);if(!b.equals(prior))throw Error('Backup collision');await rm(to)}else await rename(to,backup);
  console.log('Retained previous generated output: '+backup);
 }
 await rename(from,to);
}
async function exportCurrent(dest){
 await mkdir(dirname(dest),{recursive:true});const staged=await mkdtemp(join(dirname(dest),'.manju-current-'));
 try{
  run('scratch/manju/tools/manju/export-semantic-morph.mjs',[staged,...profile.flags]);
  const {receipt}=await readVerifiedCurrent(await readFile(join(staged,'semantic-rig.glb')));await writeFile(join(staged,'current-receipt.json'),JSON.stringify(receipt,null,2)+'\n');
  for(const name of ['semantic-rig.glb','morph-manifest.json','current-receipt.json'])await publishFile(join(staged,name),join(dest,name));console.log(JSON.stringify(receipt,null,2));return receipt;
 }finally{await rm(staged,{recursive:true,force:true})}
}
if(mode==='audit'){
 // Current-only source geometry audit uses the same immutable option selector.
 if(await exists(target))throw Error('Choose a new audit directory; never overwrite prior audit evidence');run('scratch/manju/tools/manju/check-layered-hair.mjs',[target,...profile.flags]);
}else if(mode==='export')await exportCurrent(target);
else{
 const dest=join(target,'current');await exportCurrent(dest);const js=(await build({entryPoints:[join(root,'scratch/manju/tools/manju/current-viewer.mjs')],bundle:true,format:'iife',minify:true,write:false,tsconfigRaw:{compilerOptions:{}}})).outputFiles[0].text.replaceAll('</script','<\\/script');
 const tpl=await readFile(join(root,'scratch/manju/current-viewer.html'),'utf8');await mkdir(target,{recursive:true});const stage=await mkdtemp(join(target,'.viewer-'));try{const f=join(stage,'index.html');await writeFile(f,tpl.replace('/*CURRENT_BOOT*/',()=>js));await publishFile(f,join(target,'index.html'))}finally{await rm(stage,{recursive:true,force:true})}console.log('Current ordinary viewer: '+join(target,'index.html'));
}
