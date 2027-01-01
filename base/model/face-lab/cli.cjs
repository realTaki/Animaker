'use strict';

// Optional adapter for the pinned local-only Face Lab engine. This is not a
// replacement for Animake's native carriers or a geometry acceptance gate.
const fs = require('node:fs');
const path = require('node:path');
const { spawnSync } = require('node:child_process');
const { createHash } = require('node:crypto');

const root = fs.realpathSync(path.resolve(__dirname, '../../..'));
const upstream = path.join(__dirname, 'upstream');
const lockPath = path.join(__dirname, 'upstream-lock.json');
const lock = JSON.parse(fs.readFileSync(lockPath, 'utf8'));
const hash = bytes => createHash('sha256').update(bytes).digest('hex');
const contained = (base, target) => target.startsWith(base + path.sep);
const modes = {
  fit: { script: 'agent.cjs', required: ['Fit.json', 'Fit.glb', 'Fit.obj', 'Report.json', 'Preview.png'] },
  build: { script: 'face.cjs', required: ['Face.json', 'Face.glb', 'Face.obj', 'Contours.obj', 'Face_Sliders.glb'] },
};

function verifyUpstream() {
  const names = fs.readdirSync(upstream).sort();
  const expected = lock.files.map(file => file.name).sort();
  if (JSON.stringify(names) !== JSON.stringify(expected)) throw new Error('Face Lab source roster differs from lock.');
  for (const file of lock.files) {
    const source = path.join(upstream, file.name);
    if (!fs.lstatSync(source).isFile()) throw new Error('Nonregular Face Lab source.');
    const data = fs.readFileSync(source);
    if (data.length !== file.bytes || hash(data) !== file.sha256) throw new Error('Face Lab source hash mismatch: ' + file.name);
  }
}

function exists(target) {
  try { fs.lstatSync(target); return true; }
  catch (error) { if (error.code !== 'ENOENT') throw error; return false; }
}

function destination(folder) {
  const requested = path.resolve(folder);
  const parent = fs.realpathSync(path.dirname(requested));
  const target = path.join(parent, path.basename(requested));
  const dist = path.join(root, 'dist'), scratch = path.join(root, '.scratch');
  const common = path.join(scratch, 'git-common.git');
  if ((!contained(dist, target) && !contained(scratch, target)) ||
      target === common || contained(common, target)) {
    throw new Error('Output must be a new project-local dist/ or .scratch/ child, outside Git metadata.');
  }
  if (exists(target)) throw new Error('Output already exists.');
  return { parent, target };
}

function inventory(dir, required) {
  const names = fs.readdirSync(dir).sort();
  if (!required.every(name => names.includes(name))) throw new Error('Incomplete engine export.');
  return names.map(name => {
    const file = path.join(dir, name);
    if (!fs.lstatSync(file).isFile()) throw new Error('Unexpected nonregular output.');
    const bytes = fs.readFileSync(file);
    if (!bytes.length) throw new Error('Empty engine output.');
    if (name.endsWith('.json')) JSON.parse(bytes.toString('utf8'));
    if (name.endsWith('.glb') &&
        (bytes.length < 20 || bytes.toString('ascii', 0, 4) !== 'glTF' ||
         bytes.readUInt32LE(4) !== 2 || bytes.readUInt32LE(8) !== bytes.length)) {
      throw new Error('Invalid GLB container.');
    }
    if (name.endsWith('.png') &&
        !bytes.subarray(0, 8).equals(Buffer.from([137,80,78,71,13,10,26,10]))) {
      throw new Error('Invalid PNG container.');
    }
    return { name, bytes: bytes.length, sha256: hash(bytes) };
  });
}

function run(mode, input, folder) {
  verifyUpstream();
  if (+process.versions.node.split('.')[0] < 22) throw new Error('Face Lab adapter requires Node 22+ for its permission-scoped child.');
  const spec = modes[mode];
  if (!spec) throw new Error('Expected fit or build.');
  const { parent, target } = destination(folder);
  const stat = fs.lstatSync(input);
  if (!stat.isFile()) throw new Error('Input must be a regular JSON file.');
  const raw = fs.readFileSync(input);
  const job = JSON.parse(raw.toString('utf8').replace(/^\uFEFF/, ''));
  const formats = mode === 'fit' ? ['face-landmarks/v1', 'face-pair/v1', 'face-lines/v1'] : ['face-lab/v1'];
  if (!job || typeof job !== 'object' || !formats.includes(job.format)) throw new Error('Unsupported input format for mode.');
  if (job.parameters?.lashPreset != null && job.parameters.lashPreset !== 0) throw new Error('Only procedural lashPreset 0 is available.');
  const tmp = fs.mkdtempSync(path.join(parent, '.face-lab-'));
  try {
    const snapshot = path.join(tmp, 'Job.json');
    const stage = path.join(tmp, 'result');
    fs.writeFileSync(snapshot, raw, { flag: 'wx', mode: 0o600 });
    const start = process.hrtime.bigint();
    const child = spawnSync(process.execPath, [
      '--permission', '--allow-fs-read=' + upstream, '--allow-fs-read=' + path.join(root, 'package.json'),
      '--allow-fs-read=' + tmp, '--allow-fs-write=' + tmp, path.join(upstream, spec.script), snapshot, stage,
    ], {
      cwd: root, encoding: 'utf8', timeout: 120000, maxBuffer: 16 * 1024 * 1024,
      windowsHide: true,
    });
    if (child.error || child.status !== 0) throw new Error(
      'Face Lab failed: ' + (child.error?.message || child.stderr?.trim() || 'nonzero exit'));
    const summary = JSON.parse(child.stdout);
    if (summary.ok === false) throw new Error('Face Lab rejected input.');
    const artifacts = inventory(stage, spec.required);
    const receipt = {
      format: 'animake-face-lab-receipt/v1', mode, inputSha256: hash(raw),
      upstream: lock.repository, upstreamCommit: lock.commit,
      sourceLockSha256: hash(fs.readFileSync(lockPath)), node: process.version,
      elapsedMs: Number(process.hrtime.bigint() - start) / 1e6,
      attribution: { author: 'toyxyz', originalDataLicense: 'https://creativecommons.org/licenses/by/4.0/',
        changes: 'Animake procedural-only lash adapter; original indexed preset meshes excluded; generated output uses the supplied settings.' },
      artifacts, scope: 'optional engine export; not source fidelity, topology, clearance or motion acceptance',
    };
    fs.writeFileSync(path.join(stage, 'AnimakeReceipt.json'), JSON.stringify(receipt, null, 2) + '\n', { flag: 'wx' });
    if (exists(target)) throw new Error('Output appeared during run; refusing replacement.');
    fs.renameSync(stage, target);
    return { receipt, summary };
  } finally {
    fs.rmSync(tmp, { recursive: true, force: true });
  }
}

function main(args) {
  if (args.length === 1 && args[0] === '--schema') {
    verifyUpstream();
    const contract = require('./upstream/agent.cjs').contract;
    console.log(JSON.stringify({ ...contract, animake: { supportedLashPreset: 0, upstreamCommit: lock.commit,
      note: 'Use procedural lashPreset 0 only; embedded preset mesh arrays are excluded.' } }, null, 2));
  } else if (args.length === 1 && args[0] === '--parameters') {
    verifyUpstream();
    process.stdout.write(fs.readFileSync(path.join(upstream, 'Parameters.csv')));
  } else if (args.length === 3) {
    const result = run(...args);
    console.log(JSON.stringify({ ok: true, ...result }, null, 2));
  } else {
    throw new Error('Usage: node cli.cjs --schema | --parameters | fit JOB.json NEW_DIR | build SETTINGS.json NEW_DIR');
  }
}
if (require.main === module) {
  try { main(process.argv.slice(2)); }
  catch (error) { console.error(error.message); process.exitCode = 1; }
}
module.exports = { run, destination, verifyUpstream };
