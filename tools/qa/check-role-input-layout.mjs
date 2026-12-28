import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {readFile,lstat} from 'node:fs/promises';
import {join,resolve} from 'node:path';
import {fileURLToPath} from 'node:url';

const root = fileURLToPath(new URL('../../', import.meta.url));
const hash = b => createHash('sha256').update(b).digest('hex');
const roles = ['pilot', 'manju', 'willow'];

async function exists(p) {
  try {
    await lstat(p);
    return true;
  } catch (e) {
    if (e.code === 'ENOENT') return false;
    throw e;
  }
}

assert(!(await exists(join(root, 'reference'))), 'Duplicate singular reference directory');
assert(!(await exists(join(root, 'scratch'))), 'Duplicate old task directory');
assert(!(await exists(join(root, 'inputs'))), 'Unexpected root role inputs');

let count = 0;
let bytes = 0;
const guidePath = join(root, "tasks", "geometry-guidance-provenance.json");
const guides = await exists(guidePath) ? JSON.parse(await readFile(guidePath, "utf8")) : null;
let guideCount = 0;
const guideSeen = new Set();

for (const role of roles) {
  const dir = join(root, 'tasks', role, 'inputs');
  const m = JSON.parse(await readFile(join(dir, 'manifest.json'), 'utf8'));
  assert.equal(m.role, role);
  assert.equal(m.archive_root, 'tasks/' + role + '/inputs');
  assert(Array.isArray(m.assets), role + ' manifest missing assets array');
  const seen = new Set();
  for (const a of m.assets) {
    assert(
      typeof a.path === 'string' &&
      !a.path.startsWith('/') &&
      !a.path.split('/').some(s => s === '..' || s === '') &&
      !seen.has(a.path),
      'Invalid or duplicate asset path: ' + a.path
    );
    seen.add(a.path);
    const f = resolve(dir, a.path);
    assert(f.startsWith(dir + '/'), 'Path escapes inputs dir: ' + a.path);
    const st = await lstat(f);
    assert(st.isFile() && !st.isSymbolicLink(), 'Asset must be a regular file: ' + a.path);
    const b = await readFile(f);
    if (typeof a.bytes === 'number') assert.equal(b.length, a.bytes, 'Byte size mismatch: ' + a.path);
    if (typeof a.sha256 === 'string') assert.equal(hash(b), a.sha256, 'SHA-256 mismatch: ' + a.path);
    if (a.guidance) {
      const g = a.guidance;
      assert(guides && g.source_provenance === 'tasks/geometry-guidance-provenance.json', 'Guidance source receipt: ' + a.path);
      assert(['normal','depth'].includes(g.modality) && g.encoding && Array.isArray(g.source_frames) && g.source_frames.length > 0, 'Guidance encoding/source views: ' + a.path);
      const src = guides.roles[role];
      const row = src.outputs.find(x => x.sha256 === a.sha256);
      assert(row && row.kind === g.modality && row.prompt === g.generator_prompt_key && typeof guides.prompts[row.prompt] === 'string', 'Guidance original output and prompt: ' + a.path);
      assert.deepEqual(row.size, [a.image.width, a.image.height]);
      const expected = src.source_frames.filter(x => row.frame === undefined || x.frame === row.frame);
      assert.deepEqual(g.source_frames, expected, 'Guidance source-frame identities: ' + a.path);
      assert(typeof g.encoding.decode === 'string' && (g.modality !== 'depth' || typeof g.encoding.gauge === 'string'), 'Guidance encoding/gauge: ' + a.path);
      const original = m.assets.find(x => 'tasks/' + role + '/inputs/' + x.path === g.source_video);
      assert(original && original.sha256 === g.source_video_sha256, 'Guidance source video identity: ' + a.path);
      const guideId = role + ":" + a.sha256;
      assert(!guideSeen.has(guideId), "Duplicate original guidance output: " + a.path);
      guideSeen.add(guideId); guideCount++;
    }
    count++;
    bytes += b.length;
  }
  console.log(role, m.assets.length, 'verified registered media');
}

if (guides) assert.equal(guideCount, Object.values(guides.roles).reduce((n, r) => n + r.outputs.length, 0), 'Each registered guidance output appears exactly once');

const h = join(root, 'references', 'hjt', 'generated');
const hm = JSON.parse(await readFile(join(h, 'manifest.json'), 'utf8'));
assert(Array.isArray(hm.images) && hm.images.length > 0, 'HJT generated manifest missing images');
for (const a of hm.images) {
  const f = resolve(h, a.path);
  assert(f.startsWith(h + '/'), 'Path escapes HJT generated dir: ' + a.path);
  const b = await readFile(f);
  if (typeof a.bytes === 'number') assert.equal(b.length, a.bytes, 'Byte size mismatch: ' + a.path);
  if (typeof a.sha256 === 'string') assert.equal(hash(b), a.sha256, 'SHA-256 mismatch: ' + a.path);
}
console.log(
  'Verified role input archives:', count, 'media,', bytes, 'bytes;',
  hm.images.length, 'HJT generated reference images verified'
);
