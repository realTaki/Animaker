// Runs the tool under test: {jobs: [{points, weights, axis, angle}]} on stdin, joint at the origin.
import {bendCorrection} from '../../../../base/rig/bend-correction.mjs';
let text = ''; for await (const part of process.stdin) text += part;
process.stdout.write(JSON.stringify(JSON.parse(text).jobs.map(j => bendCorrection(j.points, j.weights, j.axis, j.angle))));
