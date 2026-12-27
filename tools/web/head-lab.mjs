import {build} from 'esbuild';import {mkdir,writeFile} from 'node:fs/promises';
await mkdir('dist',{recursive:true});
const b=await build({entryPoints:['scratch/willow/preview/head-lab.ts'],bundle:true,write:false,format:'iife',minify:true,tsconfigRaw:{compilerOptions:{target:"ES2022"}}});
await writeFile('dist/willow-head-lab.html','<!doctype html><meta charset="utf-8"><style>body{margin:0;background:#f9f3e8}</style><canvas></canvas><script>'+b.outputFiles[0].text.replace(/<\/script/gi,'<\\/script')+'</script>');
