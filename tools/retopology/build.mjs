import {build} from 'esbuild';import {access, mkdir} from 'node:fs/promises';import {resolve} from 'node:path';import {spawnSync} from 'node:child_process';
const root=process.cwd(),dir=resolve('dist');await mkdir(dir,{recursive:true});
const run=(args)=>{const p=spawnSync(process.execPath,args,{stdio:'inherit',cwd:root});if(p.status!==0)throw Error('Unable to finish '+args[0]);};
const level=Number(process.argv.find(v=>/^--levels=/.test(v))?.split('=')[1]??1);if(![0,1,2].includes(level))throw Error('--levels must be 0, 1 or 2');
const input=resolve('dist/anime-pilot-fixed.glb'),raw=resolve('dist/quad-head-raw.glb'),out=resolve('dist/anime-pilot-quad.glb');
try{await access(input);}catch{run(['tools/web/build.mjs','--fixed']);}
for(const [name,args] of [['export-pilot',[input,raw,String(level)]],['paint-optics',[raw,out]]]){
 const prog=resolve('dist','retopo-'+name+'.mjs');await build({entryPoints:[resolve('tools/retopology',name+'.ts')],outfile:prog,bundle:true,format:'esm',platform:'node',target:'node20',packages:'external',tsconfig:'tsconfig.json'});run([prog,...args]);}
run(['tools/qa/check-cage-asset.mjs',out]);console.log(out);
