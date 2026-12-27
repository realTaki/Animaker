import {build} from 'esbuild';
import {spawnSync} from 'node:child_process';
const [old,prior,current='dist/willow-wardrobe.glb']=process.argv.slice(2);
if(!old||!prior)throw Error('Usage: node tools/web/check-ear-art-export.mjs OLD.glb PRIOR_HAIR_POSES [CURRENT.glb]');
await build({entryPoints:['tools/web/ear-art-motion.ts'],outfile:'dist/ear-art-motion.mjs',bundle:true,platform:'node',format:'esm',target:'node20'});
const run=(cmd,args)=>{const r=spawnSync(cmd,args,{stdio:'inherit'});if(r.status!==0)throw Error(cmd+' failed: '+r.status)};
run(process.execPath,['dist/ear-art-motion.mjs','dist/ear-art-old',old,prior,old]);
run(process.execPath,['dist/ear-art-motion.mjs','dist/ear-art-new',current,prior,old]);
run('python',['-B','tools/willow/check-ear-art.py',old,current,prior,'dist/ear-art-old','dist/ear-art-new','dist/ear-art-report.json']);
