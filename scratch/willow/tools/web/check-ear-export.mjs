import {build} from 'esbuild';
import {spawnSync} from 'node:child_process';
// Use the same exact ordinary-loader asset and physical pose manifests as
// the main hair gate. Never accept an earlier asset's pose streams.
await build({entryPoints:['scratch/willow/tools/web/ear-contact-dump.ts'],outfile:'dist/willow/ear-contact-dump.mjs',bundle:true,platform:'node',format:'esm',target:'node20'});
function run(cmd,args){const r=spawnSync(cmd,args,{stdio:'inherit'});if(r.status!==0)throw Error(cmd+' failed: '+r.status)}
run(process.execPath,['dist/willow/ear-contact-dump.mjs','dist/willow/ear-audit','dist/willow/willow-wardrobe.glb']);
run('python',['-B','scratch/willow/tools/willow/check-ear-contact.py','dist/willow/willow-wardrobe.glb','dist/willow/ear-audit','dist/willow/hair-audit']);
