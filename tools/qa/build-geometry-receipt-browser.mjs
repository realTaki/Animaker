import {build} from 'esbuild';
import {readFile,writeFile} from 'node:fs/promises';
const [asset,names,out]=process.argv.slice(2);
if(!asset||!names||!out)throw Error('Usage: build-geometry-receipt-browser.mjs asset.glb ordered-names.json private.html');
const data=await readFile(asset),mapping=JSON.parse(await readFile(names,'utf8'));
const b=await build({entryPoints:['tools/qa/geometry-receipt-browser.ts'],bundle:true,write:false,format:'iife',minify:true,tsconfigRaw:{compilerOptions:{target:'ES2022'}}});
const js=b.outputFiles[0].text.replace(/<\/script/gi,'<\\/script'),safeJSON=JSON.stringify(mapping).replace(/</g,'\\u003c');
await writeFile(out,'<!doctype html><meta charset="utf-8"><canvas></canvas><script>window.fixtureAssetBytes="'+data.toString('base64')+'";window.fixtureGeometryNames='+safeJSON+';'+js+'</script>');
