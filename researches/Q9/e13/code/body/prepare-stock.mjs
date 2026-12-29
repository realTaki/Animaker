/** Optional private stock Three.js capture packaging. Uses exact original stock.mjs.
 * Never place the generated self-contained model HTML in the repository.
 */
import fs from 'node:fs';import path from 'node:path';import {pathToFileURL}from 'node:url';
const [repoArg,workArg]=process.argv.slice(2);
if(!repoArg||!workArg)throw Error('Usage: node prepare-stock.mjs REPO PRIVATE_BODY_WORK');
const repo=path.resolve(repoArg),work=path.resolve(workArg);
if(work===repo||work.startsWith(repo+path.sep))throw Error('Private geometry output must stay outside repository');
const es=await import(pathToFileURL(path.join(repo,'node_modules/esbuild/lib/main.js')));
const order=['PC-original-copy','PC-13000','PC-12126','Mobile-original-copy'];
const assets=Object.fromEntries(order.map(n=>[n,fs.readFileSync(path.join(work,n+'.glb')).toString('base64')]));
const js=await es.build({entryPoints:[path.join(work,'stock.mjs')],bundle:true,write:false,format:'iife',platform:'browser',nodePaths:[path.join(repo,'node_modules')]});
fs.writeFileSync(path.join(work,'private-stock.html'),'<html><head><title>LOADING</title></head><body><script>window.CFG='+JSON.stringify({assets})+';</script><script>'+js.outputFiles[0].text.replace(/<\/script/gi,'<\\/script')+'</script></body></html>');
console.log('Private viewer written. Use a permitted local browser 1280×1320 and wait for DONE; retain local stock.png and NATIVE_RECEIPT.');
