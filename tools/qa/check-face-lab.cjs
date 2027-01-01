'use strict';

// Forward smoke against an actual upstream author parameter roster, not a fit
// quality benchmark, synthetic anatomy or a promoted role.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const { createHash } = require('node:crypto');
const root = path.resolve(__dirname, '../..');
const base = path.join(root, 'base/model/face-lab');
const { run, destination, verifyUpstream } = require(path.join(base, 'cli.cjs'));
const { lab, save } = require(path.join(base, 'upstream/face.cjs'));
const library = require(path.join(base, 'upstream/library.json'));
const prior = require(path.join(base, 'upstream/prior.json'));
const lock = require(path.join(base, 'upstream-lock.json'));
const sha = bytes => createHash('sha256').update(bytes).digest('hex');

function inspectGlb(file) {
  const b = fs.readFileSync(file);
  assert.equal(b.toString('ascii', 0, 4), 'glTF');
  assert.equal(b.readUInt32LE(8), b.length);
  assert.equal(b.toString('ascii', 16, 20), 'JSON');
  const gltf = JSON.parse(b.toString('utf8', 20, 20 + b.readUInt32LE(12)));
  let triangles = 0, vertices = 0, morphs = 0, primitives = 0;
  for (const mesh of gltf.meshes) for (const p of mesh.primitives) {
    assert.equal(p.mode ?? 4, 4);
    const n = gltf.accessors[p.indices].count;
    assert.equal(n % 3, 0);
    triangles += n / 3;
    vertices += gltf.accessors[p.attributes.POSITION].count;
    morphs = Math.max(morphs, p.targets?.length ?? 0);
    primitives++;
  }
  assert(triangles > 0 && vertices > 0);
  return { triangles, vertices, morphs, primitives };
}

const original = process.argv.slice(2);
assert(original.length === 0 || (original.length === 2 && original[0] === '--original-model'));
verifyUpstream();
const csv = fs.readFileSync(path.join(base, 'upstream/Parameters.csv'), 'utf8').trimEnd().split(String.fromCharCode(10));
const named = csv.slice(1).map(row => row.split(',')[0]);
const controls = [...Object.keys(lab.base), ...Object.keys(lab.details)].sort();
assert.equal(named.length, 281);
assert.deepEqual(named.sort(), controls);
// Corrected actual measured observation job is schema-admissible; do not
// repeat the historical nonlinear fit as part of routine QA.
const actualJob = require(path.join(root, 'researches/Q2/e27/train/Job.repaired.json'));
assert.equal(actualJob.format, 'face-pair/v1');
assert.doesNotThrow(() => require(path.join(base, 'upstream/agent.cjs')).validate(actualJob));
assert.throws(() => lab.build({ lashPreset: 1 }), /lashPreset 0 only/);
assert.throws(() => lab.build({ lashPreset: 12 }), /lashPreset 0 only/);
assert.throws(() => destination(path.join(root, 'base/face-lab-forbidden')), /project-local/);

const dist = path.join(root, 'dist');
const ownsDist = !fs.existsSync(dist);
if (ownsDist) fs.mkdirSync(dist);
const tmp = fs.mkdtempSync(path.join(dist, 'face-lab-qa-'));
try {
  const settings = { format: 'face-lab/v1', parameters: { ...library.faces[0].p, lashPreset: 0 }, palette: 0 };
  const input = path.join(tmp, 'author-procedural.json');
  fs.writeFileSync(input, JSON.stringify(settings));
  const output = path.join(tmp, 'forward');
  const bad = path.join(tmp, 'rejected.json');
  fs.writeFileSync(bad, JSON.stringify({ ...settings, parameters: { ...settings.parameters, lashPreset: 12 } }));
  assert.throws(() => run('build', bad, path.join(tmp, 'rejected')), /procedural lashPreset 0/);
  fs.writeFileSync(bad, JSON.stringify({ ...settings, parameters: { ...settings.parameters, missingControl: 1 } }));
  const failed = path.join(tmp, 'failed');
  assert.throws(() => run('build', bad, failed), /Face Lab failed/);
  assert(!fs.existsSync(failed));
  assert(!fs.readdirSync(tmp).some(n => n.startsWith('.face-lab-')));

  const { receipt, summary } = run('build', input, output);
  const result = JSON.parse(fs.readFileSync(path.join(output, 'Face.json'), 'utf8'));
  assert.equal(result.parameters.lashPreset, 0);
  assert.equal(result.format, 'face-lab/v1');
  assert.equal(receipt.inputSha256, sha(fs.readFileSync(input)));
  assert.equal(receipt.artifacts.length, 5);
  assert.equal(receipt.upstreamCommit, lock.commit);
  for (const artifact of receipt.artifacts) {
    const file = fs.readFileSync(path.join(output, artifact.name));
    assert.equal(artifact.bytes, file.length);
    assert.equal(artifact.sha256, sha(file));
  }
  const mesh = inspectGlb(path.join(output, 'Face.glb'));
  const variants = inspectGlb(path.join(output, 'Face_Sliders.glb'));
  assert.equal(mesh.triangles, summary.triangles + summary.quads * 2);
  assert.equal(mesh.triangles, variants.triangles);
  assert.equal(mesh.primitives, summary.parts);
  assert(variants.morphs > 0);
  assert.throws(() => run('build', input, output), /already exists/);
  assert(!fs.readdirSync(tmp).some(n => n.startsWith('.face-lab-')));

  let originalParity = null;
  if (original.length) {
    const originalFile = path.resolve(original[1]);
    const source = lock.files.find(f => f.name === 'model.js');
    assert.equal(sha(fs.readFileSync(originalFile)), source.upstreamSha256);
    const originalLab = require(originalFile)(prior);
    const originalMesh = originalLab.build(settings.parameters, settings.palette);
    const exact = {
      'Face.json': save.preset(originalMesh), 'Face.glb': save.glb(originalMesh),
      'Face.obj': save.obj(originalMesh), 'Contours.obj': save.contours(originalMesh),
      'Face_Sliders.glb': save.glb(originalMesh, save.variants(originalMesh, originalLab)),
    };
    for (const artifact of receipt.artifacts) assert.equal(artifact.sha256, sha(exact[artifact.name]), artifact.name);
    originalParity = Object.keys(exact).length;
  }
  console.log(JSON.stringify({ source: 'upstream authored face 01 controls, explicit procedural lashPreset 0',
    mesh, variants, summary, sourceLockSha256: receipt.sourceLockSha256,
    inputSha256: receipt.inputSha256, artifacts: receipt.artifacts, originalExactFiles: originalParity,
    elapsedMs: receipt.elapsedMs, rejectedPreset: true, failedRunClean: true, overwriteRefused: true }));
} finally {
  fs.rmSync(tmp, { recursive: true, force: true });
  if (ownsDist && fs.readdirSync(dist).length === 0) fs.rmdirSync(dist);
}
