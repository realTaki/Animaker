import {build} from 'esbuild';import {readFile,writeFile} from 'node:fs/promises';
const [asset='dist/willow-wardrobe.glb',output='dist/willow-asset-review.html']=process.argv.slice(2);
const glb=await readFile(asset);const b=await build({entryPoints:['tools/web/head-asset-viewer.ts'],bundle:true,write:false,format:'iife',minify:true,tsconfigRaw:{compilerOptions:{target:"ES2022"}}});
await writeFile(output,'<!doctype html><meta charset="utf-8"><style>body{margin:0;background:#f9f3e8}</style><canvas></canvas><script>window.assetBytes="'+glb.toString('base64')+'";'+b.outputFiles[0].text.replace(/<\/script/gi,'<\\/script')+'</script>');
