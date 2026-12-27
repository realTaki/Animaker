import {build} from 'esbuild';import {mkdir,writeFile} from 'node:fs/promises';
const js=(await build({entryPoints:['reference/manju/layered-hair-viewer.mjs'],bundle:true,format:'iife',minify:true,write:false})).outputFiles[0].text.replaceAll('</script','<\\/script');
await mkdir('dist/manju',{recursive:true});await writeFile('dist/manju/layered-hair.html','<!doctype html><html><head><meta charset="utf-8"><title>Layered hair geometry</title></head><body style="margin:0"><canvas></canvas><script>'+js+'</script></body></html>');
