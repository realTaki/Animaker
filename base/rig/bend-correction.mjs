/** Keeps elbows, knees and fingers from thinning when they bend.
 *
 * Ordinary skinning averages two positions, which cuts the corner: halfway
 * through a 90 degree bend a limb keeps only 71% of its depth. The correction
 * is a rest-space offset (a corrective shape) that puts each point where a
 * rotation by its *share* of the angle would have put it. Export it as a morph
 * target and drive it with the joint angle.
 */
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
export function turn(p, axis, angle) {
  const c = Math.cos(angle), s = Math.sin(angle), k = cross(axis, p), d = dot(axis, p) * (1 - c);
  return p.map((v, i) => v * c + k[i] * s + axis[i] * d);
}
/** Child-bone share at signed distance `t` past the joint; `reach` is about the limb radius. */
export function bendWeight(t, reach) {
  const u = Math.max(0, Math.min(1, t / (2 * reach) + .5));
  return u * u * (3 - 2 * u);
}
/** Edge-loop positions that such a bend needs: one on the joint and two on each side. */
export const jointLoops = reach => [-1, -.5, 0, .5, 1].map(k => k * reach);
/** Linear skinning about a joint at the origin. */
export function skin(p, weight, axis, angle) {
  const q = turn(p, axis, angle);
  return p.map((v, i) => v + (q[i] - v) * weight);
}
export function bendCorrection(points, weights, axis, angle) {
  if (points.length !== weights.length || !(Math.abs(Math.hypot(...axis) - 1) < 1e-6) || !(Math.abs(angle) <= 2.6)) throw Error('Expected matching weights, a unit axis and at most 150 degrees');
  return points.map((p, i) => {
    const w = weights[i], want = turn(p, axis, w * angle), have = skin(p, w, axis, angle), e = want.map((v, k) => v - have[k]);
    // Undo the averaged rotation: along the axis it is 1, across it a turn by
    // `lean` scaled by `keep`.
    const x = 1 - w + w * Math.cos(angle), y = w * Math.sin(angle), keep = Math.hypot(x, y), lean = Math.atan2(y, x);
    const alongAxis = axis.map(v => v * dot(axis, e)), rest = turn(e.map((v, k) => v - alongAxis[k]), axis, -lean);
    return rest.map((v, k) => v / keep + alongAxis[k]);
  });
}
