import {build} from 'esbuild';
import {spawnSync} from 'node:child_process';
import {mkdir} from 'node:fs/promises';
const onlyMotion=process.argv.includes('--motion'),out='dist/willow/hair-audit';await mkdir(out,{recursive:true});
for(const name of onlyMotion?['hair-motion-check']:['hair-motion-check','hair-contact-dump'])await build({entryPoints:['scratch/willow/tools/web/'+name+'.ts'],outfile:'dist/willow/'+name+'.mjs',bundle:true,platform:'node',format:'esm',target:'node20',tsconfigRaw:{compilerOptions:{target:'ES2022'}}});
const run=(cmd,args)=>{const process=spawnSync(cmd,args,{stdio:'inherit'});if(process.status!==0)throw Error(cmd+' failed: '+process.status)};
run(process.execPath,['dist/willow/hair-motion-check.mjs']);
if(!onlyMotion){
 run(process.execPath,['dist/willow/hair-contact-dump.mjs',out,'--dense']);
 run('python',['-B','scratch/willow/tools/willow/hair-contact-report.py',out,'--check','--asset','dist/willow/willow-wardrobe.glb']);
 run('python',['-B','scratch/willow/tools/willow/hair-pose-self.py',out,'--asset','dist/willow/willow-wardrobe.glb']);
 run('python',['-B','scratch/willow/tools/willow/hair-root-audit.py','dist/willow/willow-wardrobe.glb',out+'/standing.json',out+'/root-audit.json']);
}
