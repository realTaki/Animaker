// Build the sole optional site viewer with the repository's pinned dependencies.
import {build} from 'esbuild';
import {readFile} from 'node:fs/promises';
import {fileURLToPath} from 'node:url';
const root=fileURLToPath(new URL('../',import.meta.url));
if(process.argv.length!==3)throw Error('Usage: node site/build-viewer.mjs OUTPUT.js');
const notices=(await Promise.all([readFile(root+'LICENSE','utf8'),readFile(root+'node_modules/three/LICENSE','utf8')])).join('\n\n');
await build({entryPoints:[root+'site/viewer.mjs'],outfile:process.argv[2],bundle:true,minify:true,format:'esm',platform:'browser',legalComments:'inline',banner:{js:'/*!\n'+notices.replaceAll('*/','* /')+'\n*/'}});
