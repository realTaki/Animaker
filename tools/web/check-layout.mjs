import {readdir,readFile} from 'node:fs/promises';
import path from 'node:path';
import {build} from 'esbuild';
const entries=[];
async function visit(dir){for(const entry of await readdir(dir,{withFileTypes:true})){const f=path.join(dir,entry.name);if(entry.isDirectory()){await visit(f);continue;}if(!/\.(ts|py|mjs)$/.test(f))continue;if(/\.(ts|mjs)$/.test(f))entries.push(f);const s=await readFile(f,'utf8');for(const m of s.matchAll(/(?:from\s*|import\s*\(?)[\x22\x27](\.[^\x22\x27]+)[\x22\x27]/g)){const target=path.relative(process.cwd(),path.resolve(path.dirname(f),m[1]));if(!target.startsWith('base/'))throw Error(f+' imports outside base: '+target);}if(/^\s*(?:from|import)\s+(?:reference|scratch|tasks)\b/m.test(s))throw Error('Base Python imported a character: '+f);}}
await visit('base');console.log('layout: no base imports from a character tree');

// Bundle all common entries without character aliases, then inspect the *resolved* imports.
const {metafile}=await build({entryPoints:entries,bundle:true,write:false,outdir:'dist/base-smoke',metafile:true,logLevel:'silent',format:'esm',packages:'bundle'});
for(const k of Object.keys(metafile.inputs)){if(!k.split('/').includes('node_modules')&&!k.startsWith('base/'))throw Error('Common graph imported '+k);}
console.log('standalone base graph: '+entries.length+' entries, no character module or texture');
