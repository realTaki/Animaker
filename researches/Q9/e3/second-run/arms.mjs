// Runs the tool under test: {jobs: [{left, right, options}]} on stdin.
import {edgeSheet} from '../../../../base/garments/edge-sheet.mjs';
let text = ''; for await (const part of process.stdin) text += part;
process.stdout.write(JSON.stringify(JSON.parse(text).jobs.map(j => edgeSheet(j.left, j.right, j.options))));
