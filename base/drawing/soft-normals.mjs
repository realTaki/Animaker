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
/** Bakes a "face shadow map" for a light circling at head height from the front
 * (0) to the back (1) on the +x side. Each vertex gets [on, off]: it is lit
 * while on <= light <= off, and never when on equals off. Mirror x for the other
 * side. Points that face forward start lit, so `on` is 0 and the usual
 * one-number map is just `off`; side and back points need both numbers.
 * `bias` is the brightness needed to count as lit. It cannot be negative,
 * because a point could then be lit during two separate stretches.
 */
export function shadowIntervals(normals, {bias = 0} = {}) {
  if (!(bias >= 0 && bias < 1)) throw Error('bias must be at least 0 and below 1');
  return normals.map(n => {
    if (!n.every(Number.isFinite)) throw Error('Invalid normal');
    // n . light = level * cos(angle - facing), so the lit stretch is centred on `facing`.
    const level = Math.hypot(n[0], n[2]);
    if (level <= Math.max(bias, 1e-9)) return [0, 0];
    const facing = Math.atan2(n[0], n[2]), half = Math.acos(bias / level);
    for (const turn of [0, 2 * Math.PI]) {
      const on = Math.max(0, facing + turn - half) / Math.PI, off = Math.min(Math.PI, facing + turn + half) / Math.PI;
      if (off - on > 1e-9) return [on, off];
    }
    return [0, 0];
  });
}
/** Number of separate lit and shaded patches; 2 is a clean light/shadow split. */
export function shadowPatches(lit, faces) {
  const parent = lit.map((_, i) => i), find = i => { while (parent[i] !== i) i = parent[i] = parent[parent[i]]; return i; }, used = new Set();
  for (const f of faces) f.forEach((a, k) => { const b = f[(k + 1) % f.length]; used.add(a); if (lit[a] === lit[b]) parent[find(a)] = find(b); });
  return new Set([...used].map(find)).size;
}
