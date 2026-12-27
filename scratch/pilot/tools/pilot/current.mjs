import {build} from 'esbuild';import {createHash} from 'node:crypto';import {spawnSync} from 'node:child_process';
import {mkdir,mkdtemp,readFile,rename,rm,stat,writeFile,link,copyFile} from 'node:fs/promises';import {basename,dirname,join,resolve} from 'node:path';import {fileURLToPath} from 'node:url';import {verifyBytes} from './verify-current.mjs';
const root=fileURLToPath(new URL('../../../../',import.meta.url)),out=join(root,'dist/pilot'),mode=process.argv[2];
if(!['build','export','audit','legacy:raw','legacy:portable','legacy:fixed'].includes(mode)||process.argv.length>3)throw Error('Usage: current.mjs build|export|audit|legacy:raw|legacy:portable|legacy:fixed');
const sha=b=>createHash('sha256').update(b).digest('hex'),exists=async p=>{try{await stat(p);return true}catch(e){if(e.code==='ENOENT')return false;throw e}};
function run(script,args,dir){const p=spawnSync(process.execPath,[join(root,script),...args],{cwd:root,stdio:'inherit',env:{...process.env,ANIMAKER_PILOT_BUILD_DIR:dir}});if(p.error)throw p.error;if(p.status!==0)throw Error(script+' failed: '+p.status)}
async function publish(from,to){if(await exists(to)){const prior=await readFile(to),fresh=await readFile(from);if(prior.equals(fresh)){await rm(from);return}
 const saved=join(out,'previous-generated',basename(to)+'.'+sha(prior));await mkdir(dirname(saved),{recursive:true});if(await exists(saved)){if(!(await readFile(saved)).equals(prior))throw Error('Backup hash collision');await rm(to)}else await rename(to,saved);
 }await rename(from,to)}
async function audit(file){const receipt=await verifyBytes(await readFile(file));run('scratch/pilot/tools/qa/check-cage-asset.mjs',[file],out);return receipt}
await mkdir(out,{recursive:true});
if(mode==='audit'){console.log(await audit(join(out,'anime-pilot.glb')))}
else if(mode.startsWith('legacy:')){const d=join(out,'legacy');await mkdir(d,{recursive:true});run('scratch/pilot/tools/web/build.mjs',[{'legacy:raw':'--export','legacy:portable':'--portable','legacy:fixed':'--fixed'}[mode]],d)}
else{
 const stage=await mkdtemp(join(out,'.pilot-current-'));
 try{
  run('scratch/pilot/tools/retopology/build.mjs',[],stage);
  const path=join(stage,'anime-pilot-quad.glb'),bytes=await readFile(path),receipt=await verifyBytes(bytes);
  const names=['anime-pilot.glb','anime-pilot-portable.glb','anime-pilot-fixed.glb','anime-pilot-quad.glb'];
  // build.mjs generated this witness in our fresh private staging directory, never a user file.
  await rename(join(stage,'anime-pilot-fixed.glb'),join(stage,'raw-sculpt-witness.glb'));
  for(const name of names.slice(0,-1)){try{await link(path,join(stage,name))}catch(e){if(!['EXDEV','ENOSYS','EPERM','EOPNOTSUPP'].includes(e.code))throw e;await copyFile(path,join(stage,name))}}
  if(mode==='build'){
   run('scratch/pilot/tools/web/build.mjs',[],stage);
   const js=(await build({entryPoints:[join(root,'scratch/pilot/tools/pilot/portable-viewer.mjs')],bundle:true,format:'iife',minify:true,legalComments:'inline',tsconfigRaw:{compilerOptions:{}},write:false})).outputFiles[0].text.replaceAll('</script','<\\/script');
   const template=await readFile(join(root,'scratch/pilot/tools/pilot/portable.html'),'utf8');
   const notice=await readFile(join(root,'node_modules/three/LICENSE'),'utf8');
   await writeFile(join(stage,'index.html'),template.replace('<!-- three-license -->',()=>'<details><summary>Third-party license</summary><pre>'+notice.replaceAll('&','&amp;').replaceAll('<','&lt;')+'</pre></details>').replace('<!-- verified-glb -->',()=>bytes.toString('base64')).replace('<!-- viewer -->',()=>js));
   names.push('anime-pilot.html','index.html');
  }
  await writeFile(join(stage,'pilot-current.json'),JSON.stringify({role:'Pilot',asset:'anime-pilot.glb',...receipt},null,2)+'\n');names.push('pilot-current.json');
  for(const name of names)await publish(join(stage,name),join(out,name));
  console.log('Verified current Pilot: '+receipt.sha256+' · '+receipt.bytes+' B\n'+(mode==='build'?'Open dist/pilot/index.html for the standard loader or dist/pilot/anime-pilot.html for the anime renderer.':'Load dist/pilot/anime-pilot.glb in any standard glTF viewer.'));
 } finally {await rm(stage,{recursive:true,force:true})}
}
