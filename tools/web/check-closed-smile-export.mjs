import {build} from 'esbuild';
import {spawnSync} from 'node:child_process';
await build({entryPoints:['tools/willow/check-closed-smile-loader.ts'],outfile:'dist/check-closed-smile-loader.mjs',bundle:true,platform:'node',format:'esm',target:'node20',tsconfigRaw:{compilerOptions:{target:'ES2022'}}});
function run(cmd,args){const r=spawnSync(cmd,args,{stdio:'inherit'});if(r.status!==0)throw Error(cmd+' failed: '+r.status)}
run(process.execPath,['dist/check-closed-smile-loader.mjs']);
run('python',['-B','tools/willow/check-closed-smile.py','dist/willow-wardrobe.glb','dist/closed-smile-audit.json']);
run('python',['-B','tools/willow/check-closed-smile-optics.py','dist/willow-wardrobe.glb','dist/closed-smile-optics.json']);
