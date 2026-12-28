/** Checks for the beginner modeling helpers: hair layout, cloth sheet, bend correction, soft normals, outline. */
import assert from 'node:assert/strict';
import {spawnSync} from 'node:child_process';
import {mkdtempSync, rmSync, writeFileSync} from 'node:fs';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {BufferAttribute, BufferGeometry, Group, Mesh, MeshBasicMaterial} from 'three';
import {GLTFExporter} from 'three/addons/exporters/GLTFExporter.js';
import {layoutLocks} from '../../base/neutral-study/hair-layout.mjs';
import {taperedLockData} from '../../base/neutral-study/swept-ribbon.mjs';
import {capsuleGap, edgeSheet} from '../../base/garments/edge-sheet.mjs';
import {bendCorrection, bendWeight, skin} from '../../base/rig/bend-correction.mjs';
import {shadowIntervals, shadowPatches, softNormals} from '../../base/drawing/soft-normals.mjs';
import {inkWidth, outlineShell} from '../../base/drawing/outline-shell.mjs';
import {bumpyFace, demoHair, demoCoat, splitBox, limb} from './modeling-samples.mjs';

const closed = faces => { const seen = new Map(); for (const f of faces) f.forEach((a, k) => { const b = f[(k + 1) % f.length], key = Math.min(a, b) + ',' + Math.max(a, b); seen.set(key, [...seen.get(key) ?? [], a < b]); }); return [...seen.values()].every(v => v.length === 2 && v[0] !== v[1]); };
/** Export through three.js, read the file back in Python and report on what a viewer would load. */
globalThis.FileReader ??= class { readAsArrayBuffer(b) { b.arrayBuffer().then(r => { this.result = r; this.onloadend?.(); }); } };
async function exported(meshes) {
  const group = new Group(), dir = mkdtempSync(join(tmpdir(), 'modeling-methods-'));
  for (const [name, vertices, faces] of meshes) {
    const g = new BufferGeometry(); g.setAttribute('position', new BufferAttribute(new Float32Array(vertices.flat()), 3));
    g.setIndex(faces.flatMap(f => f.slice(1, -1).flatMap((_, i) => [f[0], f[i + 1], f[i + 2]])));
    const m = new Mesh(g, new MeshBasicMaterial()); m.name = name.replaceAll(' ', '_'); group.add(m);
  }
  try {
    const file = join(dir, 'model.glb'); writeFileSync(file, Buffer.from(await new GLTFExporter().parseAsync(group, {binary: true})));
    const run = spawnSync('python', ['-B', '-c', `import sys,json,itertools
sys.path.insert(0,'base/qa')
from mesh_report import read_glb,mesh_report,is_clean
from strict_crossing_gate import cross_exact
m=read_glb(sys.argv[1]);r={k:mesh_report(*v) for k,v in m.items()}
print(json.dumps({'reports':r,'dirty':[k for k in r if not is_clean(r[k])],'pairs':[[a,b] for a,b in itertools.combinations(m,2) if len(cross_exact(*m[a],*m[b]))]}))`, file], {encoding: 'utf8'});
    assert.equal(run.status, 0, run.stderr); return JSON.parse(run.stdout);
  } finally { rmSync(dir, {recursive: true}); }
}
const volume = (v, faces) => faces.reduce((s, f) => s + f.slice(1, -1).reduce((q, _, i) => { const [a, b, c] = [v[f[0]], v[f[i + 1]], v[f[i + 2]]]; return q + (a[0] * (b[1] * c[2] - b[2] * c[1]) + a[1] * (b[2] * c[0] - b[0] * c[2]) + a[2] * (b[0] * c[1] - b[1] * c[0])) / 6; }, 0), 0);

{ // Hair: separate closed locks, buried roots, one tip each, scalp covered from behind.
  const {skull, locks, solids} = demoHair();
  const inside = p => Math.hypot(...p.map((v, i) => (v - skull.center[i]) / skull.radii[i]));
  assert(locks.length >= 15 && locks.length <= 30, 'a hairstyle of 15 to 30 locks');
  for (const [i, d] of solids.entries()) {
    assert(closed(d.faces) && volume(d.vertices, d.faces) > 0, locks[i].name + ' is a closed outward solid');
    assert(inside(locks[i].guide.points[0]) < 1, locks[i].name + ' root is buried');
    assert(inside(locks[i].guide.points.at(-1)) > 1, locks[i].name + ' tip is free');
  }
  const file = await exported(solids.map((d, i) => [locks[i].name, d.vertices, d.faces]));
  assert.equal(Object.keys(file.reports).length, locks.length); assert.deepEqual(file.dirty, []);
  const tris = solids.flatMap(d => d.faces.flatMap(f => f.slice(1, -1).map((_, i) => [f[0], f[i + 1], f[i + 2]].map(k => d.vertices[k]))));
  const views = [[180, 0], [135, 0], [225, 0], [180, 35], [135, 35], [180, -20]], cover = views.map(([yaw, pitch]) => {
    const [ca, sa, cp, sp] = [Math.cos(yaw * Math.PI / 180), Math.sin(yaw * Math.PI / 180), Math.cos(pitch * Math.PI / 180), Math.sin(pitch * Math.PI / 180)];
    const look = ([x, y, z]) => { const h = x * sa + z * ca; return [x * ca - z * sa, y * cp - h * sp, y * sp + h * cp]; }, seenTris = tris.map(t => t.map(look));
    let seen = 0, covered = 0;
    // Scalp: the skull behind the ears and above the nape, wherever this camera sees it.
    for (let i = 0; i < 9; i++) for (let j = 0; j <= 20; j++) {
      const t = (.08 + .5 * i / 8) * Math.PI, a = Math.PI / 2 + Math.PI * j / 20, n = [Math.sin(t) * Math.sin(a), Math.cos(t), Math.sin(t) * Math.cos(a)];
      const p = look(n.map((v, k) => skull.center[k] + skull.radii[k] * v)); if (look(n.map((v, k) => v / skull.radii[k]))[2] <= 1) continue; seen++;
      if (seenTris.some(([a, b, c]) => { const e = (u, v) => (v[0] - u[0]) * (p[1] - u[1]) - (v[1] - u[1]) * (p[0] - u[0]), A = e(b, c), B = e(c, a), C = e(a, b), s = A + B + C; return Math.abs(s) > 1e-12 && A / s >= 0 && B / s >= 0 && C / s >= 0 && (A * a[2] + B * b[2] + C * c[2]) / s > p[2]; })) covered++;
    }
    return Math.round(covered / seen * 100);
  });
  assert(Math.min(...cover) >= 90, 'scalp shows through: ' + cover);
  assert.throws(() => layoutLocks({...skull, layers: [{name: 'bad', count: 0}]}), /Invalid hair layer/);
  assert.throws(() => taperedLockData({kind: 'centripetal-catmull-rom', points: [[0, 0, 0]]}, [0, 0, 1], locks[0].options));
  console.log(`hair: exported GLB has ${locks.length} clean closed locks; scalp behind the ears covered ${cover.join('/')}% from ${views.map(v => v.join('°,')).join(' ')}°; ${file.pairs.length} of ${locks.length * (locks.length - 1) / 2} lock pairs still cross (not fixed by the layout)`);
}
{ // Cloth: closed, borders kept, outside the body even between vertices.
  const {sheet, body, left} = demoCoat(), {vertices: v, faces, across} = sheet;
  assert(closed(faces) && volume(v, faces) > 0); assert.deepEqual((await exported([['coat', v, faces]])).dirty, []);
  assert(Math.hypot(...v[0].map((x, i) => x - left[0][i])) < 1e-9 && Math.hypot(...v[(across + 1) * sheet.down].map((x, i) => x - left.at(-1)[i])) < 1e-9);
  const least = Math.min(...faces.flatMap(f => { const m = f.reduce((s, k) => s.map((x, i) => x + v[k][i] / f.length), [0, 0, 0]); return [m, ...f.map(k => v[k])].flatMap(p => body.map(c => capsuleGap(p, c).gap)); }));
  assert(least > 0, 'cloth enters the body by ' + -least);
  const bare = demoCoat({avoid: []}).sheet.vertices;
  assert(bare.some(p => body.some(c => capsuleGap(p, c).gap < 0)), 'the example must need the clearance step');
  assert.throws(() => edgeSheet([[0, 0, 0]], left, {outward: [0, 0, 1]}), /Invalid cloth/);
  console.log(`cloth: closed sheet, smallest body clearance ${(least * 1000).toFixed(1)} mm`);
}
{ // Bend: middle-ring depth with and without the correction.
  const {points, weights, ring} = limb(bendWeight), axis = [1, 0, 0], report = [];
  for (const degrees of [45, 90, 135]) {
    const angle = degrees * Math.PI / 180, fix = bendCorrection(points, weights, axis, angle);
    const depth = move => { const q = ring.map(move); return Math.max(...q.map(a => Math.max(...q.map(b => Math.hypot(a[1] - b[1], a[2] - b[2]))))); };
    const rest = depth(i => points[i]), plain = depth(i => skin(points[i], weights[i], axis, angle)) / rest;
    const fixed = depth(i => skin(points[i].map((x, k) => x + fix[i][k]), weights[i], axis, angle)) / rest;
    assert(Math.abs(plain - Math.cos(angle / 2)) < 1e-6 && Math.abs(fixed - 1) < 1e-6);
    report.push(`${degrees}: ${Math.round(plain * 100)}% -> ${Math.round(fixed * 100)}%`);
  }
  assert.throws(() => bendCorrection(points, weights, axis, Math.PI), /150/);
  console.log('bend: joint depth kept at ' + report.join(', '));
}
{ // Face shading: patches over a light sweep; geometry untouched.
  const {positions, normals, faces, proxy} = bumpyFace(), soft = softNormals(positions, normals, proxy);
  const sweep = n => { let worst = 0, total = 0; for (let a = 10; a <= 170; a += 10) { const l = [Math.sin(a * Math.PI / 180), 0, Math.cos(a * Math.PI / 180)], k = shadowPatches(n.map(v => v[0] * l[0] + v[2] * l[2] > 0), faces); worst = Math.max(worst, k); total += k / 17; } return [total, worst]; };
  const [raw, rawWorst] = sweep(normals), [clean, cleanWorst] = sweep(soft);
  assert(rawWorst > 2 && cleanWorst === 2);
  // The map must agree with the real dot product for normals facing every way, not only forward.
  const probes = [...soft, ...normals, [1, 0, 0], [-1, 0, 0], [0, 0, -1], [.6, 0, -.8], [-.6, 0, -.8], [0, 1, 0], [.5, .8, -.33]];
  for (const bias of [0, .2]) for (const [i, [on, off]] of shadowIntervals(probes, {bias}).entries()) for (let k = 0; k <= 60; k++) {
    const a = Math.PI * k / 60, level = probes[i][0] * Math.sin(a) + probes[i][2] * Math.cos(a) - bias;
    if (Math.abs(level) > 1e-6) assert.equal(on < off && k / 60 >= on && k / 60 <= off, level > 0, `normal ${probes[i]} light ${k * 3} bias ${bias}`);
  }
  assert.deepEqual(shadowIntervals([[1, 0, 0]])[0], [0, 1]); assert.throws(() => shadowIntervals(soft, {bias: -.1}), /bias/);
  assert.deepEqual(softNormals(positions, normals, {...proxy, mask: () => 0}).map(n => n.map(v => +v.toFixed(9))), normals.map(n => n.map(v => +v.toFixed(9))));
  console.log(`face: light/shadow patches ${raw.toFixed(1)} on average (worst ${rawWorst}) -> ${clean.toFixed(1)} (worst ${cleanWorst})`);
}
{ // Outline: copies of one corner stay together, the shell is inside out.
  const {positions, normals, triangles} = splitBox(), w = .05, shell = outlineShell(positions, triangles, () => w);
  const tear = moved => Math.max(...positions.flatMap((p, i) => positions.map((q, j) => Math.hypot(...p.map((v, k) => v - q[k])) < 1e-9 ? Math.hypot(...moved[i].map((v, k) => v - moved[j][k])) : 0)));
  const naive = positions.map((p, i) => p.map((v, k) => v + normals[i][k] * w));
  assert(tear(naive) > w && tear(shell.positions) < 1e-12);
  assert(volume(positions, triangles) > 0 && volume(shell.positions, shell.triangles) < -volume(positions, triangles));
  assert(shell.positions.every((p, i) => Math.abs(Math.hypot(...p.map((v, k) => v - positions[i][k])) - w) < 1e-9));
  const uneven = outlineShell(positions, triangles, (_, i) => i % 2 ? .01 : .05);
  assert(tear(uneven.positions) < 1e-12, 'copies that ask for different widths must still move together');
  const file = await exported([['shell', shell.positions, triangles], ['uneven', uneven.positions, triangles]]); assert.deepEqual(file.dirty, []);
  assert.throws(() => outlineShell(positions, triangles, () => NaN), /Ink width/);
  assert(Math.abs(inkWidth(2, 5, 90, 1000) - .02) < 1e-12); assert.equal(inkWidth(2, 50, 90, 1000, [0, .05]), .05);
  console.log(`outline: corner tear ${(tear(naive) / w).toFixed(2)} ink widths -> 0`);
}
