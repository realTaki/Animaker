import { build } from 'esbuild';
import { readFileSync,existsSync } from 'node:fs';
import { resolve } from 'node:path';
import {createHash} from 'node:crypto';
if(!process.env.ANIMAKER_REPO_ROOT)throw Error('Set ANIMAKER_REPO_ROOT to the exact historical source checkout');
const repo=resolve(process.env.ANIMAKER_REPO_ROOT);
const sha=p=>createHash('sha256').update(readFileSync(p)).digest('hex');
const expected=JSON.parse(readFileSync('source-checks.json','utf8'));
for(const [name,h]of Object.entries(expected)){const q=resolve(repo,name);if(sha(q)!==h)throw Error('Exact canonical source differs: '+name);}
const optional=resolve('loft185/node_modules/three/examples/jsm/geometries/LoftGeometry.js');if(!existsSync(optional))console.warn('Optional r185 absent: reported unavailable');else if(sha(optional)!=='e49b03dc9b057fe4ba1a12e3a5dabd99d28ede21ce7ea87394efedeb8b4a5e53')throw Error('Wrong official LoftGeometry version/bytes');
await build({entryPoints:['harness.ts'],outfile:'harness-bundled.mjs',bundle:true,platform:'node',format:'esm',target:'node20',external:['./loft_impl.mjs'],plugins:[{name:'canonical-read-only',setup(b){
 b.onResolve({filter:/^@animaker\//},a=>({path:resolve(repo,a.path.slice('@animaker/'.length))}));
 b.onLoad({filter:/\/scratch\/willow\/model\/hair\.ts$/},a=>({contents:readFileSync(a.path,'utf8')+'\nexport {fitHairGuides};\n',loader:'ts',resolveDir:resolve(a.path,'..')}));
}}]});
console.log('Verified exact canonical baseline source files; esbuild exposes existing function via export only.');
