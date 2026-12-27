import {build} from 'esbuild';
import {spawnSync} from 'node:child_process';
await build({entryPoints:['tools/willow/check-calm-loader.ts'],outfile:'dist/check-calm-loader.mjs',bundle:true,platform:'node',format:'esm',target:'node20'});
function run(cmd,args){const r=spawnSync(cmd,args,{stdio:'inherit'});if(r.status!==0)throw Error(cmd+' failed: '+r.status)}
run(process.execPath,['dist/check-calm-loader.mjs']);
run('python',['-B','tools/willow/check-calm-export.py','dist/willow-wardrobe.glb','dist/calm-audit.json']);
run('python',['-B','tools/willow/check-calm-mouth-preservation.py','dist/willow-wardrobe.glb','dist/calm-jaw-mouth-gate.json']);
run('python',['-B','tools/willow/check-fringe-expressions.py','dist/willow-wardrobe.glb','dist/calm-fringe-gate.json']);
