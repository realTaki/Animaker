/** Small neutral shapes shared by the modeling-method check and its figure. */
import {layoutLocks} from '../../base/neutral-study/hair-layout.mjs';
import {taperedLockData} from '../../base/neutral-study/swept-ribbon.mjs';
import {edgeSheet} from '../../base/garments/edge-sheet.mjs';

export function demoHair() {
  const skull = {center: [0, 0, 0], radii: [.078, .082, .085]};
  const common = {thickness: .007, crown: 14};
  const layers = [
    {...common, name: 'under back', count: 6, from: 95, to: 265, length: .27, width: .027, lift: .002},
    {...common, name: 'outer back', count: 7, from: 80, to: 280, length: .25, width: .025, lift: .017},
    {...common, name: 'side', count: 2, from: 55, to: 95, length: .20, width: .017, lift: .013},
    {...common, name: 'other side', count: 2, from: -95, to: -55, length: .20, width: .017, lift: .013},
    {...common, name: 'fringe', count: 5, from: -58, to: 58, length: .125, width: .020, lift: .015, vary: .1},
  ];
  const locks = layoutLocks({...skull, layers});
  return {skull, locks, solids: locks.map(l => taperedLockData(l.guide, l.normal, {samples: 18, archSteps: 8, backSteps: 2, ...l.options}))};
}
export function demoCoat(more = {}) {
  const left = [[-.16, .5, .09], [-.20, .25, .10], [-.25, 0, .11]], right = left.map(([x, y, z]) => [-x, y, z]);
  const body = [{a: [0, .5, 0], b: [0, .3, 0], r: .11}, {a: [-.08, .25, .03], b: [-.09, 0, .06], r: .075}, {a: [.08, .25, .03], b: [.09, 0, .06], r: .075}];
  return {left, right, body, sheet: edgeSheet(left, right, {outward: [0, 0, 1], bulge: .02, folds: 4, depth: .022, avoid: body, gap: .008, ...more})};
}
/** An upright tube bending about x at the origin. */
export function limb(weight, radius = .05, half = .2, rows = 41, around = 24) {
  const points = [], faces = [];
  for (let j = 0; j < rows; j++) for (let i = 0; i < around; i++) { const a = i / around * 2 * Math.PI; points.push([radius * Math.cos(a), -half + 2 * half * j / (rows - 1), radius * Math.sin(a)]); }
  for (let j = 0; j < rows - 1; j++) for (let i = 0; i < around; i++) { const k = (i + 1) % around; faces.push([j * around + i, (j + 1) * around + i, (j + 1) * around + k, j * around + k]); }
  const middle = (rows - 1) / 2 * around;
  return {points, faces, weights: points.map(p => weight(p[1], radius)), ring: Array.from({length: around}, (_, i) => middle + i)};
}
/** A head-sized ellipsoid with nose, cheeks, brow and mouth relief. */
export function bumpyFace(rows = 72, around = 96) {
  const radii = [.08, .105, .095], bumps = [[0, -.015, .020, .010, .020], [-.035, -.030, .006, .016, .016], [.035, -.030, .006, .016, .016], [-.030, .018, -.008, .015, .010], [.030, .018, -.008, .015, .010], [0, -.052, .006, .016, .005], [0, -.062, -.004, .018, .004]];
  const positions = [], faces = [];
  for (let j = 0; j <= rows; j++) for (let i = 0; i < around; i++) {
    const t = Math.PI * (.02 + .96 * j / rows), a = 2 * Math.PI * i / around, p = [radii[0] * Math.sin(t) * Math.sin(a), radii[1] * Math.cos(t), radii[2] * Math.sin(t) * Math.cos(a)];
    if (p[2] > 0) for (const [x, y, h, sx, sy] of bumps) p[2] += h * Math.exp(-(((p[0] - x) / sx) ** 2) - ((p[1] - y) / sy) ** 2);
    positions.push(p);
  }
  for (let j = 0; j < rows; j++) for (let i = 0; i < around; i++) { const k = (i + 1) % around; faces.push([j * around + i, (j + 1) * around + i, (j + 1) * around + k, j * around + k]); }
  const normals = positions.map(() => [0, 0, 0]);
  for (const f of faces) {
    const [a, b, c, d] = f.map(k => positions[k]), u = c.map((v, k) => v - a[k]), v = d.map((x, k) => x - b[k]);
    const n = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
    for (const k of f) n.forEach((x, i) => { normals[k][i] += x; });
  }
  return {positions, faces, normals: normals.map(n => { const l = Math.hypot(...n); return n.map(v => v / l); }), proxy: {center: [0, 0, 0], radii}};
}
/** A cube whose corners are repeated per side, as in any hard-edged export. */
export function splitBox(h = .5) {
  const positions = [], normals = [], triangles = [];
  for (const axis of [0, 1, 2]) for (const s of [-1, 1]) {
    const k = positions.length, b = (axis + 1) % 3, c = (axis + 2) % 3;
    for (const [u, v] of [[-1, -1], [1, -1], [1, 1], [-1, 1]]) { const p = [0, 0, 0], n = [0, 0, 0]; p[axis] = s * h; p[b] = u * h; p[c] = v * h; n[axis] = s; positions.push(p); normals.push(n); }
    triangles.push(...[[k, k + 1, k + 2], [k, k + 2, k + 3]].map(t => s > 0 ? t : [...t].reverse()));
  }
  return {positions, normals, triangles};
}
