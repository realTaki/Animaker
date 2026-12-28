// Runs the tool under test on arrays from run.py: {positions, normals, center, radii, mask, strength} on stdin.
import {softNormals} from '../../../../base/drawing/soft-normals.mjs';
let text = ''; for await (const part of process.stdin) text += part;
const {positions, normals, center, radii, arms} = JSON.parse(text);
process.stdout.write(JSON.stringify(arms.map(mask => softNormals(positions, normals, {center, radii, mask: (_, i) => mask[i]}))));
