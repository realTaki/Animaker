import {build} from 'esbuild';import {mkdir,writeFile} from 'node:fs/promises';
const js=(await build({entryPoints:['tools/manju/morph-readback-viewer.mjs'],bundle:true,format:'iife',minify:true,write:false})).outputFiles[0].text.replaceAll('</script','<\\/script');
await mkdir('dist/manju',{recursive:true});await writeFile('dist/manju/morph-readback.html','<!doctype html><html><head><meta charset="utf-8"><title>Actual GLTF morph readback</title></head><body style="margin:0"><canvas></canvas><script>'+js+'</script></body></html>');
