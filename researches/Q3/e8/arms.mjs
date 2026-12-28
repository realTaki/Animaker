// Builds locks from JSON on stdin with this repository's own operators, and times the simulation. Prints JSON.
import {readFileSync} from 'node:fs';
import {sweptRibbonData, taperedLockData} from '../../../base/neutral-study/swept-ribbon.mjs';
import {layoutLocks} from '../../../base/neutral-study/hair-layout.mjs';
import {time} from './swing.mjs';

const job = JSON.parse(readFileSync(0));
const mesh = d => ({v: d.vertices, t: Array.from({length: d.indices.length / 3}, (_, i) => d.indices.slice(3 * i, 3 * i + 3))});
const out = {};
if (job.rails) out.rails = job.rails.map(({rows, normal, options}) => mesh(sweptRibbonData(rows, normal, options)));
if (job.layout) out.layout = layoutLocks(job.layout).map(l => ({name: l.name, ...mesh(taperedLockData(l.guide, l.normal, {...l.options, samples: 16}))}));
if (job.swing) out.swing = time(job.swing);
console.log(JSON.stringify(out));
