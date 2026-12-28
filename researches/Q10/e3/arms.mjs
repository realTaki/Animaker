// Runs the tool under test: a JSON list of {positions, triangles, widths: [[one number per vertex], ...]} on stdin.
import {inkWidth, outlineShell} from '../../../base/drawing/outline-shell.mjs';
let text = ''; for await (const part of process.stdin) text += part;
const {parts, views} = JSON.parse(text);
const widths = views.map(v => inkWidth(v.pixels, v.distance, v.fov, v.height));
process.stdout.write(JSON.stringify({widths, shells: parts.map(({positions, triangles, taper}) => widths.map(w => [() => w, (_, i) => w * taper[i]].map(f => outlineShell(positions, triangles, f).positions)))}));
