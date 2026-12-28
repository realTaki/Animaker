/** Ink outline as a slightly larger, inside-out copy of the mesh.
 *
 * The copy must move each *place* once. Meshes repeat a vertex wherever the
 * colour map or a hard edge is split; moving those copies along their own
 * normals tears the ink open at every corner. Here copies that share a position
 * share one angle-weighted direction.
 */
const sub = (a, b) => a.map((v, i) => v - b[i]), len = a => Math.hypot(...a);
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
/** World width that covers `pixels` on screen. Clamp it so far figures do not turn black. */
export function inkWidth(pixels, distance, fovDegrees, screenHeight, [least, most] = [0, Infinity]) {
  return Math.max(least, Math.min(most, pixels * 2 * distance * Math.tan(fovDegrees * Math.PI / 360) / screenHeight));
}
/** `width(position, index)` gives the ink width: thin at lock tips and inner mouth, thick at the jaw. */
export function outlineShell(positions, triangles, width, tolerance = 1e-6) {
  const place = new Map(), group = positions.map(p => { const k = p.map(v => Math.round(v / tolerance)).join(); if (!place.has(k)) place.set(k, place.size); return place.get(k); });
  const sum = Array.from({length: place.size}, () => [0, 0, 0]);
  for (const t of triangles) {
    const n = cross(sub(positions[t[1]], positions[t[0]]), sub(positions[t[2]], positions[t[0]])), area = len(n);
    if (area < 1e-18) continue;
    t.forEach((v, k) => {
      const a = sub(positions[t[(k + 1) % 3]], positions[v]), b = sub(positions[t[(k + 2) % 3]], positions[v]);
      const angle = Math.acos(Math.max(-1, Math.min(1, (a[0] * b[0] + a[1] * b[1] + a[2] * b[2]) / (len(a) * len(b)))));
      n.forEach((x, i) => { sum[group[v]][i] += x / area * angle; });
    });
  }
  return {
    positions: positions.map((p, i) => { const n = sum[group[i]], l = len(n), w = width(p, i); return l < 1e-9 ? [...p] : p.map((v, a) => v + n[a] / l * w); }),
    triangles: triangles.map(([a, b, c]) => [a, c, b]),
  };
}
