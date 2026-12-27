import {build} from 'esbuild';
import {mkdir} from 'node:fs/promises';
import {spawnSync} from 'node:child_process';
const output='dist/willow/expression-audit';await mkdir(output,{recursive:true});
await build({entryPoints:['scratch/willow/tools/willow/expression-dump.ts'],outfile:'dist/willow/expression-dump.mjs',bundle:true,platform:'node',format:'esm',target:'node20',tsconfigRaw:{compilerOptions:{target:'ES2022'}}});
function run(cmd,args){const r=spawnSync(cmd,args,{stdio:'inherit'});if(r.status!==0)throw Error(cmd+' failed: '+r.status);}
run(process.execPath,['dist/willow/expression-dump.mjs',output]);
run('python',['-B','scratch/willow/tools/willow/check-expression.py',output]);
