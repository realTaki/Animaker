/** Cloth stretched between two edge lines, with folds, thickness and body clearance.
 *
 * Draw where the left and right borders of a coat front, skirt panel or cape
 * run; the sheet fills the space. Folds grow from the pinned top to the hem.
 * `avoid` lists capsules {a, b, r} for the limbs and trunk under the cloth.
 * Returns a closed solid: inner side, outer side and a rim.
 */
const sub = (a, b) => a.map((v, i) => v - b[i]), dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const mad = (a, b, k) => a.map((v, i) => v + b[i] * k), len = a => Math.hypot(...a);
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const unit = a => { const l = len(a); if (l < 1e-12) throw Error('Degenerate cloth sheet'); return a.map(v => v / l); };

/** Point at fraction t of a polyline's length. */
export function along(line, t) {
  const d = line.slice(1).map((p, i) => len(sub(p, line[i])));
  let want = Math.max(0, Math.min(1, t)) * d.reduce((a, b) => a + b, 0), i = 0;
  while (i < d.length - 1 && want > d[i]) want -= d[i++];
  return mad(line[i], sub(line[i + 1], line[i]), d[i] ? Math.min(1, want / d[i]) : 0);
}
/** Signed distance from a point to a capsule, and the closest axis point. */
export function capsuleGap(p, {a, b, r}) {
  const d = sub(b, a), t = Math.max(0, Math.min(1, dot(sub(p, a), d) / (dot(d, d) || 1))), axis = mad(a, d, t);
  return {gap: len(sub(p, axis)) - r, axis};
}
export function edgeSheet(left, right, {outward, across = 24, down = 20, bulge = 0, folds = 3, depth = .015, phase = 0, thickness = .003, avoid = [], gap = .006} = {}) {
  const line = l => Array.isArray(l) && l.length > 1 && l.every(p => Array.isArray(p) && p.length === 3 && p.every(Number.isFinite));
  if (!line(left) || !line(right) || !outward || !(len(outward) > 0) || across < 2 || down < 2 || !(thickness > 0)) throw Error('Invalid cloth edges');
  const out = unit(outward), inner = [];
  for (let j = 0; j <= down; j++) for (let i = 0; i <= across; i++) {
    const u = i / across, v = j / down, l = along(left, v), p = mad(l, sub(along(right, v), l), u);
    // Folds vanish at both borders, so neighbouring panels still meet.
    let q = mad(p, out, Math.sin(Math.PI * u) * (bulge + depth * v * Math.sin(2 * Math.PI * folds * u + phase)));
    for (let pass = 0; pass < 4; pass++) for (const c of avoid) {
      const {gap: g, axis} = capsuleGap(q, c);
      if (g < gap) { const away = sub(q, axis); q = mad(axis, len(away) > 1e-9 ? unit(away) : out, c.r + gap); }
    }
    inner.push(q);
  }
  const W = across + 1, at = (i, j) => inner[Math.max(0, Math.min(down, j)) * W + Math.max(0, Math.min(across, i))];
  const flip = dot(cross(sub(at(across, 0), at(0, 0)), sub(at(0, down), at(0, 0))), out) < 0 ? -1 : 1;
  const outer = inner.map((p, k) => { const i = k % W, j = Math.floor(k / W); return mad(p, unit(cross(sub(at(i + 1, j), at(i - 1, j)), sub(at(i, j + 1), at(i, j - 1)))), flip * thickness); });
  const n = inner.length, quads = [], id = (i, j) => j * W + i;
  for (let j = 0; j < down; j++) for (let i = 0; i < across; i++) {
    const q = [id(i, j), id(i + 1, j), id(i + 1, j + 1), id(i, j + 1)];
    quads.push([...q].reverse(), q.map(k => k + n));
  }
  const rim = [];
  for (let i = 0; i < across; i++) rim.push(id(i, 0));
  for (let j = 0; j < down; j++) rim.push(id(across, j));
  for (let i = across; i > 0; i--) rim.push(id(i, down));
  for (let j = down; j > 0; j--) rim.push(id(0, j));
  rim.forEach((a, k) => { const b = rim[(k + 1) % rim.length]; quads.push([a, b, b + n, a + n]); });
  const faces = flip > 0 ? quads : quads.map(q => [...q].reverse());
  return {vertices: [...inner, ...outer], faces, innerCount: n, across, down};
}
