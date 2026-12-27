import {build} from 'esbuild';import {readFile,writeFile} from 'node:fs/promises';
const glb=await readFile('dist/willow-wardrobe.glb');const b=await build({entryPoints:['tools/web/head-asset-viewer.ts'],bundle:true,write:false,format:'iife',minify:true,tsconfigRaw:{compilerOptions:{target:"ES2022"}}});
await writeFile('dist/willow-asset-review.html','<!doctype html><meta charset="utf-8"><style>body{margin:0;background:#f9f3e8}</style><canvas></canvas><script>window.assetBytes="'+glb.toString('base64')+'";'+b.outputFiles[0].text.replace(/<\/script/gi,'<\\/script')+'</script>');
