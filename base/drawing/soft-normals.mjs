/** Clean cartoon shadows on a face: light a simple shape instead of the real one.
 *
 * A two-tone shader turns every small bump into a hard-edged stain. Here the
 * shading normals of the face are borrowed from an ellipsoid around the head;
 * the geometry and its outline do not change. `mask` (0..1 per vertex) keeps
 * the real normals where they are wanted, such as ears, neck and nose tip.
 */
const unit = v => { const l = Math.hypot(...v) || 1; return v.map(x => x / l); };
export function softNormals(positions, normals, {center, radii, mask = () => 1}) {
  if (positions.length !== normals.length || radii.some(r => !(r > 0))) throw Error('Invalid proxy or normals');
  return positions.map((p, i) => {
    const k = Math.max(0, Math.min(1, mask(p, i))), e = unit(p.map((v, a) => (v - center[a]) / radii[a] ** 2));
    return unit(normals[i].map((v, a) => v * (1 - k) + e[a] * k));
  });
}
/** Bakes the usual "face shadow map": one number per vertex for a light circling
 * at head height from the front (0) to the back (1) on the +x side. The vertex
 * is lit while the light's position is below its number. Mirror x for the other
 * side. Because it is one number, a shadow edge can only sweep once.
 */
export function shadowThresholds(normals, {bias = 0, steps = 90} = {}) {
  return normals.map(n => {
    let last = 0;
    for (let i = 0; i <= steps; i++) {
      const a = Math.PI * i / steps;
      if (n[0] * Math.sin(a) + n[2] * Math.cos(a) <= bias) break;
      last = (i + 1) / (steps + 1);
    }
    return last;
  });
}
/** Number of separate lit and shaded patches; 2 is a clean light/shadow split. */
export function shadowPatches(lit, faces) {
  const parent = lit.map((_, i) => i), find = i => { while (parent[i] !== i) i = parent[i] = parent[parent[i]]; return i; }, used = new Set();
  for (const f of faces) f.forEach((a, k) => { const b = f[(k + 1) % f.length]; used.add(a); if (lit[a] === lit[b]) parent[find(a)] = find(b); });
  return new Set([...used].map(find)).size;
}
