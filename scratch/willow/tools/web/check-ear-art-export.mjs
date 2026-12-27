import {build} from 'esbuild';
import {spawnSync} from 'node:child_process';
const [old,prior,current='dist/willow/willow-wardrobe.glb']=process.argv.slice(2);
if(!old||!prior)throw Error('Usage: node scratch/willow/tools/web/check-ear-art-export.mjs OLD.glb PRIOR_HAIR_POSES [CURRENT.glb]');
await build({entryPoints:['scratch/willow/tools/web/ear-art-motion.ts'],outfile:'dist/willow/ear-art-motion.mjs',bundle:true,platform:'node',format:'esm',target:'node20'});
const run=(cmd,args)=>{const r=spawnSync(cmd,args,{stdio:'inherit'});if(r.status!==0)throw Error(cmd+' failed: '+r.status)};
run(process.execPath,['dist/willow/ear-art-motion.mjs','dist/willow/ear-art-old',old,prior,old]);
run(process.execPath,['dist/willow/ear-art-motion.mjs','dist/willow/ear-art-new',current,prior,old]);
run('python',['-B','scratch/willow/tools/willow/check-ear-art.py',old,current,prior,'dist/willow/ear-art-old','dist/willow/ear-art-new','dist/willow/ear-art-report.json']);
