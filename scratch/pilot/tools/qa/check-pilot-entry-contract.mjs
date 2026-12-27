import assert from 'node:assert/strict';import {readFile} from 'node:fs/promises';
import {current} from '../../current-profile.mjs';import {verifyBytes,verifyLoaded} from '../pilot/verify-current.mjs';
const {scripts}=JSON.parse(await readFile(new URL('../../../../package.json',import.meta.url)));
for(const name of ['pilot:export','pilot:export:glb','pilot:export:cage','pilot:export:fixed','pilot:export:portable'])assert.equal(scripts[name],scripts["pilot:export"]);
assert.equal(scripts["pilot:build"],'node scratch/pilot/tools/pilot/current.mjs build');assert.notEqual(scripts['pilot:export:legacy:raw'],scripts["pilot:export"]);
await assert.rejects(verifyBytes(new Uint8Array(64)),/length/);
await assert.rejects(verifyBytes(new Uint8Array(current.bytes)),/SHA-256/);
for(const q of current.approvedVariants){assert(Object.isFrozen(q));await assert.rejects(verifyBytes(new Uint8Array(q.bytes)),/SHA-256/);}
assert.throws(()=>verifyLoaded({scene:{traverse:()=>{},getObjectByName:()=>null},animations:[]}),/feature check/);
// A warmed checkout may still have an old physical prototype with the former root-level filename.
const entry=await readFile(new URL('../pilot/current.mjs',import.meta.url),'utf8');
for(const basename of ['anime-pilot.glb','anime-pilot-portable.glb','anime-pilot-fixed.glb','anime-pilot-quad.glb'])assert.match(entry,new RegExp("'"+basename.replaceAll('.','\\.')+"'"));
console.log('PASS: one current build/export authority; wrong-size, equal-length invalid and legacy graph rejected.');
