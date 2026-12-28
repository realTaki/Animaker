/** Blocks out separate tapered locks in layers. A starting point, not a hairstyle:
 * roots are evenly spaced and neighbouring locks may cut through each other.
 *
 * Every lock is its own closed solid with thickness, a buried root and a single
 * pointed tip; this file only decides where they go. The solid itself comes
 * from `taperedLockData` in swept-ribbon.mjs. The skull is an ellipsoid with
 * +y up and +z front, azimuth 0 at the front and 90 at +x.
 *
 * A layer: {name, count, from, to, crown, length, width, thickness, lift}
 *   from/to    azimuth range in degrees that the roots are spread over
 *   crown      degrees down from the top of the skull where roots start
 *   length     root to tip along the lock, model units
 *   width      half width at the widest place; thickness is the full depth
 *   lift       how far the lock rides above the skull; larger = outer layer
 *   vary       0..1 length variation between neighbours (default .15)
 */
const rad = Math.PI / 180;
export function layoutLocks({center, radii, layers, bury = .04, points = 7}) {
  const vec = v => Array.isArray(v) && v.length === 3 && v.every(Number.isFinite);
  if (!vec(center) || !vec(radii) || radii.some(r => r <= 0) || !Array.isArray(layers) || !layers.length) throw Error('Invalid skull or layers');
  const locks = [];
  layers.forEach((layer, depth) => {
    const {name, count, from, to, crown, length, width, thickness, lift, vary = .15} = layer;
    if (!Number.isInteger(count) || count < 1 || [from, to, crown, length, width, thickness, lift, vary].some(v => !Number.isFinite(v)) || length <= 0 || width <= 0 || thickness <= 0 || lift < 0 || crown <= 0 || crown >= 90)
      throw Error('Invalid hair layer ' + name);
    for (let i = 0; i < count; i++) {
      // Odd layers shift half a step, so an outer lock covers an inner gap.
      const step = (to - from) / count, azimuth = from + step * (i + .5 + (depth % 2 ? .25 : -.25));
      const s = Math.sin(azimuth * rad), c = Math.cos(azimuth * rad);
      const on = (polar, out) => [center[0] + (radii[0] + out) * Math.sin(polar) * s, center[1] + (radii[1] + out) * Math.cos(polar), center[2] + (radii[2] + out) * Math.sin(polar) * c];
      const reach = length * (1 + vary * Math.sin(i * 2.4 + depth));
      const mean = (radii[0] + radii[1] + radii[2]) / 3, guide = [on(crown * rad, -bury * mean)];
      for (let k = 1; k < points; k++) {
        const along = reach * k / (points - 1), polar = crown * rad + along / mean, side = Math.PI / 2;
        // Leave the scalp at a slant, follow the skull to its widest level, then hang.
        const p = on(Math.min(polar, side), lift * Math.min(1, k / 2));
        if (polar > side) p[1] -= (polar - side) * mean;
        guide.push(p);
      }
      locks.push({
        name: `${name} ${i + 1}`, layer: name, azimuth, guide: {kind: 'centripetal-catmull-rom', points: guide}, normal: [s, .35, c],
        options: {profile: [[0, width * .55, thickness * .7], [.35, width, thickness], [.75, width * .72, thickness * .8], [1, 0, 0]]},
      });
    }
  });
  return locks;
}
