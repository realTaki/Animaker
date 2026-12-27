// Use the same standalone host aliases as the pilot, never a Clay SDK or service.
import {build} from 'esbuild';
import {readFile,writeFile,mkdir} from 'node:fs/promises';
import {fileURLToPath} from 'node:url';import {join} from 'node:path';import {spawnSync} from 'node:child_process';
const root=fileURLToPath(new URL('../../../../',import.meta.url));const dist=join(root,'dist/willow');await mkdir(dist,{recursive:true});
const cli=process.argv[2],browser=!cli,opts={tsconfigRaw:{compilerOptions:{target:"ES2022"}},bundle:true,absWorkingDir:root,loader:{'.png':'dataurl'},logLevel:'warning',metafile:true};
function validateGraph(meta){for(const k of Object.keys(meta.inputs)){if(k.split('/').includes('node_modules')||k.startsWith('base/')||k.startsWith('scratch/willow/')||k.startsWith('scratch/willow/tools/web/willow-'))continue;throw Error('Willow graph imports a foreign character/module: '+k);}console.log('Willow build uses only shared base and Willow role modules');}
if(browser){
 const v=await build({...opts,entryPoints:['scratch/willow/preview/viewer.ts'],write:false,minify:true,format:'iife',target:'es2020',legalComments:'inline'});
 validateGraph(v.metafile);
 const txt=await readFile(join(root,'scratch/willow/preview/index.html'),'utf8');
 const notices=await Promise.all(['LICENSE','node_modules/three/LICENSE','node_modules/three-bvh-csg/LICENSE','node_modules/three-mesh-bvh/LICENSE'].map(n=>readFile(join(root,n),'utf8')));
 await writeFile(join(dist,'willow-wardrobe.html'),txt.replace('<!-- bundle -->',()=>'<script>'+v.outputFiles[0].text.replace(/<\/script/gi,'<\\/script')+'</script><template id="licenses">'+notices.join('\n').replaceAll('&','&amp;').replaceAll('<','&lt;')+'</template>'));
}else{const js=join(dist,'willow-check.mjs');const v=await build({...opts,entryPoints:['scratch/willow/tools/web/willow-check.ts'],outfile:js,format:'esm',platform:'node',target:'node20'});validateGraph(v.metafile);process.exitCode=spawnSync(process.execPath,[js,cli],{cwd:root,stdio:'inherit'}).status??1;}
