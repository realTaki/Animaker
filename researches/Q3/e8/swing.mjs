// Head-turn simulation shared by both arms: chains of points that are pulled back to their rest pose, more weakly
// towards the tip, kept at length, and kept out of skull, neck and shoulders. Vertices follow one chain, or a mix of
// the nearest two. Units: 303 per head, y down. The head turns by 60 degrees each way, one second each way.
const STEP = 1 / 60, TURN = 60 * Math.PI / 180;
const yawAt = t => TURN * Math.sin(Math.PI * t / 2);
const SOLIDS = [[[0, 120, 0], [0, 120, 0], 122], [[0, 290, -20], [0, 420, -20], 46], [[-150, 440, -20], [150, 440, -20], 42]];

export function rig(chains, pieces) {
  const N = chains[0].length, C = chains.length, rest = Float64Array.from(chains.flat(2)), now = rest.slice(), was = rest.slice();
  const len = new Float64Array(C * N);
  for (let c = 0; c < C; c++) for (let k = 0; k < N - 1; k++) { const a = (c * N + k) * 3; len[c * N + k] = Math.hypot(rest[a + 3] - rest[a], rest[a + 4] - rest[a + 1], rest[a + 5] - rest[a + 2]); }
  // pull towards rest per step: firm at the root, loose at the tip
  const pull = Float64Array.from({length: N}, (_, k) => k < 2 ? 1 : .22 * (1 - k / (N - 1)) ** 1.5 + .012);
  function step(yaw) {
    const s = Math.sin(yaw), c = Math.cos(yaw);
    for (let i = 0; i < C * N; i++) {
      const a = 3 * i, k = i % N, gx = rest[a] * c + rest[a + 2] * s, gy = rest[a + 1], gz = rest[a + 2] * c - rest[a] * s, p = pull[k];
      if (k < 2) { now[a] = gx; now[a + 1] = gy; now[a + 2] = gz; continue; }
      const x = now[a], y = now[a + 1], z = now[a + 2];
      now[a] = x + (x - was[a]) * .93 + (gx - x) * p; now[a + 1] = y + (y - was[a + 1]) * .93 + (gy - y) * p; now[a + 2] = z + (z - was[a + 2]) * .93 + (gz - z) * p;
      was[a] = x; was[a + 1] = y; was[a + 2] = z;
    }
    for (let it = 0; it < 4; it++) for (let j = 0; j < C; j++) for (let k = 1; k < N - 1; k++) {
      const a = (j * N + k) * 3, b = a + 3, dx = now[b] - now[a], dy = now[b + 1] - now[a + 1], dz = now[b + 2] - now[a + 2], L = Math.sqrt(dx * dx + dy * dy + dz * dz) || 1e-9;
      const f = (L - len[j * N + k]) / L, wa = k < 2 ? 0 : .5, wb = 1 - wa;
      now[a] += dx * f * wa; now[a + 1] += dy * f * wa; now[a + 2] += dz * f * wa; now[b] -= dx * f * wb; now[b + 1] -= dy * f * wb; now[b + 2] -= dz * f * wb;
    }
    for (const [p, q, r] of SOLIDS) { const ex = q[0] - p[0], ey = q[1] - p[1], ez = q[2] - p[2], ee = ex * ex + ey * ey + ez * ez;
      for (let i = 0; i < C * N; i++) { if (i % N < 2) continue; const a = 3 * i, h = ee ? Math.max(0, Math.min(1, ((now[a] - p[0]) * ex + (now[a + 1] - p[1]) * ey + (now[a + 2] - p[2]) * ez) / ee)) : 0;
        const x = now[a] - p[0] - h * ex, y = now[a + 1] - p[1] - h * ey, z = now[a + 2] - p[2] - h * ez, d = Math.sqrt(x * x + y * y + z * z); if (d < r && d > 1e-6) { const g = r / d - 1; now[a] += x * g; now[a + 1] += y * g; now[a + 2] += z * g; } } }
  }
  // where each vertex sits on its chain(s)
  const total = pieces.reduce((n, p) => n + p.v.length, 0), at = new Int32Array(total * 2), along = new Float64Array(total * 2), share = new Float64Array(total * 2), home = new Float64Array(total * 3);
  let i = 0;
  for (const {v, chain} of pieces) for (const x of v) {
    home.set(x, 3 * i);
    const near = (chain === undefined ? chains.map((_, c) => c) : [chain]).map(c => { let best = [Infinity, 0];
      for (let k = 0; k < N - 1; k++) { const a = (c * N + k) * 3, d = [0, 1, 2].map(q => rest[a + 3 + q] - rest[a + q]), w = [0, 1, 2].map(q => x[q] - rest[a + q]), dd = d[0] ** 2 + d[1] ** 2 + d[2] ** 2;
        const h = Math.max(0, Math.min(1, (d[0] * w[0] + d[1] * w[1] + d[2] * w[2]) / dd)), m = Math.hypot(...w.map((u, q) => u - h * d[q])); if (m < best[0]) best = [m, k + h]; }
      return [best[0], c, best[1]]; }).sort((a, b) => a[0] - b[0]).slice(0, 2);
    const w = near.map(n => 1 / (n[0] ** 2 + 25)), sum = w.reduce((a, b) => a + b);
    near.forEach((n, q) => { at[2 * i + q] = n[1]; along[2 * i + q] = n[2]; share[2 * i + q] = w[q] / sum; });
    i++;
  }
  const M = new Float64Array(C * N * 9), out = new Float32Array(total * 3);
  function move(yaw) {
    const s = Math.sin(yaw), c = Math.cos(yaw);
    for (let j = 0; j < C; j++) for (let k = 0; k < N; k++) { // turn of each link: the head's yaw, then the smallest turn onto the link's present direction
      const n = j * N + k, a = 3 * (j * N + Math.min(k, N - 2)), rx = rest[a + 3] - rest[a], ry = rest[a + 4] - rest[a + 1], rz = rest[a + 5] - rest[a + 2], L = Math.sqrt(rx * rx + ry * ry + rz * rz);
      const ux = (rx * c + rz * s) / L, uy = ry / L, uz = (rz * c - rx * s) / L; let vx = now[a + 3] - now[a], vy = now[a + 4] - now[a + 1], vz = now[a + 5] - now[a + 2]; const K = Math.sqrt(vx * vx + vy * vy + vz * vz) || 1e-9; vx /= K; vy /= K; vz /= K;
      const X = uy * vz - uz * vy, Y = uz * vx - ux * vz, Z = ux * vy - uy * vx, e = ux * vx + uy * vy + uz * vz, h = 1 / Math.max(1 + e, .05);
      const r0 = e + h * X * X, r1 = h * X * Y - Z, r2 = h * X * Z + Y, r3 = h * X * Y + Z, r4 = e + h * Y * Y, r5 = h * Y * Z - X, r6 = h * X * Z - Y, r7 = h * Y * Z + X, r8 = e + h * Z * Z, m = 9 * n;
      M[m] = r0 * c - r2 * s; M[m + 1] = r1; M[m + 2] = r0 * s + r2 * c; M[m + 3] = r3 * c - r5 * s; M[m + 4] = r4; M[m + 5] = r3 * s + r5 * c; M[m + 6] = r6 * c - r8 * s; M[m + 7] = r7; M[m + 8] = r6 * s + r8 * c; }
    out.fill(0);
    for (let i = 0; i < total; i++) for (let q = 0; q < 2; q++) { const w = share[2 * i + q]; if (!w) continue;
      const t = along[2 * i + q], k = Math.min(N - 2, t | 0), h = t - k, n = at[2 * i + q] * N + k, a = 3 * n, g = Math.min(1, Math.max(0, h)), m = 9 * n, o = m + 9 * (k < N - 2 ? 1 : 0);
      const x = home[3 * i] - rest[a] - h * (rest[a + 3] - rest[a]), y = home[3 * i + 1] - rest[a + 1] - h * (rest[a + 4] - rest[a + 1]), z = home[3 * i + 2] - rest[a + 2] - h * (rest[a + 5] - rest[a + 2]);
      for (let d = 0; d < 3; d++) { const A = M[m + 3 * d] * x + M[m + 3 * d + 1] * y + M[m + 3 * d + 2] * z, B = M[o + 3 * d] * x + M[o + 3 * d + 1] * y + M[o + 3 * d + 2] * z; out[3 * i + d] += w * (now[a + d] + h * (now[a + 3 + d] - now[a + d]) + A + g * (B - A)); } }
    return out;
  }
  return {step, move, out};
}

/** Sixteen even moments of one full turn after a warm-up turn, in the head's own frame, and the cost per frame. */
export function time({chains, pieces, moments = 16, frames = 600}) {
  const r = rig(chains, pieces), poses = [], back = (o, yaw) => { const s = Math.sin(yaw), c = Math.cos(yaw), p = []; for (let i = 0; i < o.length; i += 3) p.push(+(o[i] * c - o[i + 2] * s).toFixed(2), +o[i + 1].toFixed(2), +(o[i + 2] * c + o[i] * s).toFixed(2)); return p; };
  for (let f = 1; f <= 480; f++) { const yaw = yawAt(f * STEP); r.step(yaw); if (f > 240 && (f - 240) % (240 / moments) === 0) poses.push(back(r.move(yaw), yaw)); }
  const a = [], b = [];
  for (let f = 0; f < frames; f++) { const yaw = yawAt(f * STEP), t0 = performance.now(); r.step(yaw); const t1 = performance.now(); r.move(yaw); a.push(t1 - t0); b.push(performance.now() - t1); }
  const mid = x => x.sort((p, q) => p - q)[x.length >> 1];
  return {poses, simulate: mid(a), move: mid(b)};
}
