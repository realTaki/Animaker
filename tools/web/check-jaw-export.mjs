import {build} from 'esbuild';import {spawnSync} from 'node:child_process';
await build({entryPoints:['tools/willow/jaw-motion-dump.ts'],outfile:'dist/jaw-motion-dump.mjs',bundle:true,platform:'node',format:'esm',target:'node20',tsconfigRaw:{compilerOptions:{target:'ES2022'}}});
function run(cmd,args){const r=spawnSync(cmd,args,{stdio:'inherit'});if(r.status!==0)throw Error(cmd+' failed: '+r.status)}
run(process.execPath,['dist/jaw-motion-dump.mjs','dist/willow-wardrobe.glb','dist/jaw-audit']);
run('python',['-B','tools/willow/check-jaw-export.py','dist/willow-wardrobe.glb','dist/jaw-audit']);
