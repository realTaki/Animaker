import {build} from 'esbuild';
import {spawnSync} from 'node:child_process';
await build({entryPoints:['scratch/willow/tools/willow/check-blink-loader.ts'],outfile:'dist/willow/check-blink-loader.mjs',bundle:true,platform:'node',format:'esm',target:'node20',tsconfigRaw:{compilerOptions:{target:'ES2022'}}});
function run(cmd,args){const r=spawnSync(cmd,args,{stdio:'inherit'});if(r.status!==0)throw Error(cmd+' failed: '+r.status)}
run(process.execPath,['dist/willow/check-blink-loader.mjs']);
run('python',['-B','scratch/willow/tools/willow/check-blink-export.py','dist/willow/willow-wardrobe.glb','dist/willow/blink-audit.json']);
