import {build} from 'esbuild';
import {spawnSync} from 'node:child_process';
await build({entryPoints:['scratch/willow/tools/willow/check-calm-loader.ts'],outfile:'dist/willow/check-calm-loader.mjs',bundle:true,platform:'node',format:'esm',target:'node20'});
function run(cmd,args){const r=spawnSync(cmd,args,{stdio:'inherit'});if(r.status!==0)throw Error(cmd+' failed: '+r.status)}
run(process.execPath,['dist/willow/check-calm-loader.mjs']);
run('python',['-B','scratch/willow/tools/willow/check-calm-export.py','dist/willow/willow-wardrobe.glb','dist/willow/calm-audit.json']);
run('python',['-B','scratch/willow/tools/willow/check-calm-mouth-preservation.py','dist/willow/willow-wardrobe.glb','dist/willow/calm-jaw-mouth-gate.json']);
run('python',['-B','scratch/willow/tools/willow/check-fringe-expressions.py','dist/willow/willow-wardrobe.glb','dist/willow/calm-fringe-gate.json']);
