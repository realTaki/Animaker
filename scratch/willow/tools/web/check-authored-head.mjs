import {build} from 'esbuild';import {spawnSync} from 'node:child_process';
await build({entryPoints:['scratch/willow/tools/willow/check-authored-head.ts'],outfile:'dist/willow/check-authored-head.mjs',bundle:true,platform:'node',format:'esm',target:'node20',tsconfigRaw:{compilerOptions:{target:'ES2022'}}});
const r=spawnSync(process.execPath,['dist/willow/check-authored-head.mjs'],{stdio:'inherit'});if(r.status!==0)throw Error('Actual authored head equivalence failed: '+r.status);
