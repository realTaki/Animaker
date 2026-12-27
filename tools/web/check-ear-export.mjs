import {build} from 'esbuild';
import {spawnSync} from 'node:child_process';
// Use the same exact ordinary-loader asset and physical pose manifests as
// the main hair gate. Never accept an earlier asset's pose streams.
await build({entryPoints:['tools/web/ear-contact-dump.ts'],outfile:'dist/ear-contact-dump.mjs',bundle:true,platform:'node',format:'esm',target:'node20'});
function run(cmd,args){const r=spawnSync(cmd,args,{stdio:'inherit'});if(r.status!==0)throw Error(cmd+' failed: '+r.status)}
run(process.execPath,['dist/ear-contact-dump.mjs','dist/ear-audit','dist/willow-wardrobe.glb']);
run('python',['-B','tools/willow/check-ear-contact.py','dist/willow-wardrobe.glb','dist/ear-audit','dist/hair-audit']);
