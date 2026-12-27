import {build} from 'esbuild';import {access, mkdir} from 'node:fs/promises';import {resolve} from 'node:path';import {spawnSync} from 'node:child_process';
const root=process.cwd(),dir=resolve(process.env.ANIMAKER_PILOT_BUILD_DIR||'dist/research-cage');await mkdir(dir,{recursive:true});
const run=(args)=>{const p=spawnSync(process.execPath,args,{stdio:'inherit',cwd:root,env:{...process.env,ANIMAKER_PILOT_BUILD_DIR:dir}});if(p.status!==0)throw Error('Unable to finish '+args[0]);};
const level=Number(process.argv.find(v=>/^--levels=/.test(v))?.split('=')[1]??1);if(![0,1,2].includes(level))throw Error('--levels must be 0, 1 or 2');
// Re-export current source by default. An existing dist file may belong to
// an earlier role/profile; silently reusing it makes visual QA meaningless.
const arg=process.argv.find(v=>v.startsWith('--input-fixed='));
if(arg==='--input-fixed=')throw Error('Missing explicit frozen GLB path');
const input=resolve(arg?arg.slice('--input-fixed='.length):resolve(dir,'anime-pilot-fixed.glb')),raw=resolve(dir,'quad-head-raw.glb'),out=resolve(dir,'anime-pilot-quad.glb');
if(arg)await access(input);else run(['scratch/pilot/tools/web/build.mjs','--fixed']);
const optics=resolve(dir,'quad-head-optics.glb');
for(const [name,args] of [['export-pilot',[input,raw,String(level)]],['paint-optics',[raw,optics]],['../portable/pilot-groom-atlas',['attach',optics,resolve('scratch/pilot/texture/groom-pigment'),out]]]){
 const prog=resolve(dir,'retopo-'+name.split('/').at(-1)+'.mjs');await build({entryPoints:[resolve('scratch/pilot/tools/retopology',name+'.ts')],outfile:prog,bundle:true,format:'esm',platform:'node',target:'node20',packages:'external',tsconfig:'scratch/pilot/tsconfig.json'});run([prog,...args]);}
run(['scratch/pilot/tools/qa/check-cage-asset.mjs',out]);console.log(out);
