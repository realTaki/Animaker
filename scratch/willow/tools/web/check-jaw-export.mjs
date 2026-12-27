import {build} from 'esbuild';import {spawnSync} from 'node:child_process';
await build({entryPoints:['scratch/willow/tools/willow/jaw-motion-dump.ts'],outfile:'dist/willow/jaw-motion-dump.mjs',bundle:true,platform:'node',format:'esm',target:'node20',tsconfigRaw:{compilerOptions:{target:'ES2022'}}});
function run(cmd,args){const r=spawnSync(cmd,args,{stdio:'inherit'});if(r.status!==0)throw Error(cmd+' failed: '+r.status)}
run(process.execPath,['dist/willow/jaw-motion-dump.mjs','dist/willow/willow-wardrobe.glb','dist/willow/jaw-audit']);
run('python',['-B','scratch/willow/tools/willow/check-jaw-export.py','dist/willow/willow-wardrobe.glb','dist/willow/jaw-audit']);
