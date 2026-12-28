"""Pictures of a GLB from exact camera angles, on the CPU: outline mask, plain clay, visible edges, parts and depth.

    python base/qa/render_views.py MODEL.glb OUT --yaw 0,45,90,180
    python base/qa/render_views.py MODEL.glb OUT --yaw 0,90 --only 'Head*' --wire '*cage*' --morph Blink=.5

One picture maker for every "render at the panel's angle" step. No browser, graphics card or Blender, and the same input
always gives the same pixels. Yaw 0 looks at the front (+Z), yaw 90 at the figure's left side, pitch looks down from above.
Orthographic unless --distance is given. A pixel belongs to the nearest triangle under its centre. The back of a face is
hidden where the file's material says so, as in any viewer; --cull none shows both sides everywhere. No textures, shaders,
outline shells or cast shadows: this shows form, not the finished look. The wire shows the triangles of the file, so an
authored quad appears with its diagonal.

To repeat a round exactly, pass its record: --like OLD/views.json takes over every camera and the picture size.

Writes NAME-mask.png, NAME-clay.png, NAME-wire.png (binary, hidden edges left out), NAME-parts.png and NAME-depth.npy
(metres from the camera plane, NaN outside) plus views.json with the exact cameras, in the formats that
multiview_diagnostics.py reads.
"""
import argparse
import colorsys
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

try:
    from posed_glb import PosedGLB, join
except ImportError:  # imported as a package module
    from .posed_glb import PosedGLB, join

PASSES = ('mask', 'clay', 'wire', 'parts', 'depth')


class Camera:
    """Looks at `target` from `yaw` degrees round and `pitch` degrees up; `span` is the picture height in metres at the target."""

    def __init__(self, target, span, yaw=0., pitch=0., size=(900, 800), distance=None):
        a, e = np.radians([yaw, pitch])
        back = np.array([np.sin(a) * np.cos(e), np.sin(e), np.cos(a) * np.cos(e)])
        right = np.array([np.cos(a), 0., -np.sin(a)])
        self.axes = np.array([right, np.cross(back, right), back])  # right, up, towards the camera
        self.target, self.span, self.size, self.distance = np.asarray(target, float), float(span), tuple(size), distance
        self.yaw, self.pitch = float(yaw), float(pitch)

    def __call__(self, points):
        """Pixel x, pixel y (down) and nearness (larger is closer, linear across a triangle in the picture)."""
        q = (points - self.target) @ self.axes.T
        k = 1. if self.distance is None else self.distance / (self.distance - q[:, 2])
        if self.distance is not None and q[:, 2].max() >= self.distance:
            raise ValueError('part of the model is behind the camera')
        s = self.size[0] / self.span * k
        return np.c_[self.size[1] / 2 + q[:, 0] * s, self.size[0] / 2 - q[:, 1] * s, q[:, 2] if self.distance is None else k]

    def towards(self, near):
        """Metres from the target plane towards the camera."""
        return near if self.distance is None else self.distance * (1 - 1 / near)

    def describe(self):
        return {'yaw_deg': self.yaw, 'pitch_deg': self.pitch, 'projection': 'orthographic' if self.distance is None else 'perspective',
                'distance_m': self.distance, 'target_m': self.target.tolist(), 'picture_height_m': self.span,
                'pixels': [self.size[1], self.size[0]], 'pixels_per_metre_at_target': self.size[0] / self.span,
                'axes_right_up_back': self.axes.tolist()}


def _runs(first, count):
    """Numbers first..first+count-1 of every run in one list, with the run each belongs to."""
    run = np.repeat(np.arange(len(count)), count)
    return run, np.arange(len(run)) - np.repeat(np.cumsum(count) - count, count) + first[run]


def raster(xyz, tri, size, one_sided=False, chunk=1_000_000):
    """Nearest triangle (-1 where empty), its corner weights and the nearness at every pixel centre.

    `xyz` comes from a Camera. Triangles marked `one_sided` (one value or one per triangle) are left out when they face away.
    """
    h, w = size
    p = xyz[tri]
    area = (p[:, 1, 0] - p[:, 0, 0]) * (p[:, 2, 1] - p[:, 0, 1]) - (p[:, 1, 1] - p[:, 0, 1]) * (p[:, 2, 0] - p[:, 0, 0])
    lo = np.maximum(np.ceil(p[:, :, :2].min(1) - .5), 0).astype(int)
    hi = np.minimum(np.floor(p[:, :, :2].max(1) - .5), [w - 1, h - 1]).astype(int)
    facing = (area < 0) | ~np.broadcast_to(np.asarray(one_sided, bool), len(tri))  # y points down, so facing us is negative
    ids = np.flatnonzero((np.abs(area) > 1e-12) & (hi >= lo).all(1) & facing)
    near, best, bary = np.full(h * w, -np.inf), np.full(h * w, -1), np.zeros((h * w, 3))
    # Every pixel row of every triangle, then the stretch of pixel centres inside it on that row.
    run, y = _runs(lo[ids, 1], hi[ids, 1] - lo[ids, 1] + 1)
    t = ids[run]
    left, right = np.full(len(t), np.inf), np.full(len(t), -np.inf)
    for k in range(3):
        a, b = p[t, k], p[t, (k + 1) % 3]
        d = b[:, 1] - a[:, 1]
        with np.errstate(divide='ignore', invalid='ignore'):
            f = (y + .5 - a[:, 1]) / d
        on = (d != 0) & (f >= -1e-9) & (f <= 1 + 1e-9)
        x = a[on, 0] + f[on] * (b[on, 0] - a[on, 0])
        left[on], right[on] = np.minimum(left[on], x), np.maximum(right[on], x)
    ok = right >= left
    t, y, left, right = t[ok], y[ok], left[ok], right[ok]
    x0 = np.maximum(np.ceil(left - .5 - 1e-7), 0).astype(int)
    x1 = np.minimum(np.floor(right - .5 + 1e-7), w - 1).astype(int)
    ok = x1 >= x0
    t, y, x0, count = t[ok], y[ok], x0[ok], (x1 - x0 + 1)[ok]
    total, start = np.cumsum(count), 0
    while start < len(t):
        stop = max(start + 1, int(np.searchsorted(total, (total[start - 1] if start else 0) + chunk)))
        run, x = _runs(x0[start:stop], count[start:stop])
        tt, yy = t[start:stop][run], y[start:stop][run]
        a, b, c = p[tt, 0], p[tt, 1], p[tt, 2]
        px, py, s = x + .5, yy + .5, area[tt]
        u = ((c[:, 0] - b[:, 0]) * (py - b[:, 1]) - (c[:, 1] - b[:, 1]) * (px - b[:, 0])) / s
        v = ((a[:, 0] - c[:, 0]) * (py - c[:, 1]) - (a[:, 1] - c[:, 1]) * (px - c[:, 0])) / s
        z, at = u * a[:, 2] + v * b[:, 2] + (1 - u - v) * c[:, 2], yy * w + x
        ahead = np.flatnonzero(z > near[at])
        order = ahead[np.lexsort((-tt[ahead], z[ahead], at[ahead]))]  # equal depth: the lower triangle number wins
        if len(order):
            pick = order[np.r_[np.flatnonzero(np.diff(at[order])), len(order) - 1]]
            near[at[pick]], best[at[pick]], bary[at[pick]] = z[pick], tt[pick], np.c_[u[pick], v[pick], 1 - u[pick] - v[pick]]
        start = stop
    return best.reshape(h, w), bary.reshape(h, w, 3), near.reshape(h, w)


def clay(points, tri, hit, camera, light=(-.45, .55, .7)):
    """Flat grey shading by the real triangle normals, lit from the upper left of the camera. Not smoothed, so folds show."""
    p = points[tri]
    n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]) @ camera.axes.T
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-30)
    n = np.where(n[:, 2:] < 0, -n, n)
    shade = .3 + .7 * np.clip(n @ (np.asarray(light) / np.linalg.norm(light)), 0, 1)
    out = np.full((*hit.shape, 3), 250, np.uint8)
    out[hit >= 0] = (np.array([226, 220, 214]) * shade[hit[hit >= 0], None]).astype(np.uint8)
    return out


def faces_us(xyz, tri):
    """Which triangles show their front to the camera."""
    p = xyz[tri]  # y points down, so a front runs clockwise and its area is negative
    return (p[:, 1, 0] - p[:, 0, 0]) * (p[:, 2, 1] - p[:, 0, 1]) - (p[:, 1, 1] - p[:, 0, 1]) * (p[:, 2, 0] - p[:, 0, 0]) < 0


def visible_edges(xyz, tri, near, slack):
    """Triangle edges in front of or on the surface, one pixel wide. `slack` is in the unit of `near`.
    Leave out triangles that are not drawn (`faces_us`), or their edges show up where nothing hides them."""
    h, w = near.shape
    e = np.unique(np.sort(np.vstack([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), axis=1), axis=0)
    a, b = xyz[e[:, 0]], xyz[e[:, 1]]
    steps = np.maximum(np.ceil(np.abs(b - a)[:, :2].max(1)), 1).astype(int) + 1
    run, k = _runs(np.zeros(len(e), int), steps)
    q = a[run] + (k / (steps[run] - 1))[:, None] * (b - a)[run]
    x, y = np.floor(q[:, 0]).astype(int), np.floor(q[:, 1]).astype(int)
    ok = (x >= 0) & (x < w) & (y >= 0) & (y < h)
    x, y, z = x[ok], y[ok], q[ok, 2]
    # An edge on the outline lies half a pixel outside the filled area, so the deepest surface next to it decides. Empty
    # pixels say nothing: with them, a hidden back edge would show all along the outline.
    pad = np.pad(np.where(np.isfinite(near), near, np.inf), 1, constant_values=np.inf)
    behind = np.min([pad[y + 1 + i, x + 1 + j] for i in (-1, 0, 1) for j in (-1, 0, 1)], axis=0)
    out = np.zeros((h, w), bool)
    seen = (z >= behind - slack) | np.isinf(behind)
    out[y[seen], x[seen]] = True
    return out


def part_colours(n):
    return np.array([[int(255 * c) for c in colorsys.hsv_to_rgb(k * .61803 % 1, .45 + .3 * (k % 3) / 2, .92 - .25 * (k % 2))] for k in range(n)], np.uint8)


def draw(parts, camera, passes=PASSES, cull='file', wire=None):
    """Arrays for the wanted passes. `wire` limits the edges to these parts; other parts still hide them.
    cull: 'file' follows each material, 'back' hides every back, 'none' hides nothing."""
    points, tri, owner = join(parts)
    xyz = camera(points)
    one_sided = {'file': np.array([not p.two_sided for p in parts])[owner], 'back': True, 'none': False}[cull]
    hit, _, near = raster(xyz, tri, camera.size, one_sided)
    out = {'hit': hit, 'mask': hit >= 0}
    if 'clay' in passes:
        out['clay'] = clay(points, tri, hit, camera)
    if 'parts' in passes:
        out['parts'] = np.where((hit >= 0)[..., None], part_colours(len(parts))[owner[np.maximum(hit, 0)]], 255).astype(np.uint8)
    if 'depth' in passes:
        away = (camera.distance or 0) - camera.towards(near)
        if camera.distance is None:  # any plane in front of everything will do; the choice is written to views.json
            away = away + 10 * camera.span
        out['depth'] = np.where(hit >= 0, away, np.nan).astype(np.float32)
    if 'wire' in passes:
        chosen = np.ones(len(tri), bool) if wire is None else np.isin(owner, [k for k, p in enumerate(parts) if p.name in wire])
        chosen &= faces_us(xyz, tri) | ~np.broadcast_to(one_sided, len(tri))
        slack = camera.span * .002  # metres; about two pixels of a 900 pixel picture
        out['wire'] = visible_edges(xyz, tri[chosen], near, slack if camera.distance is None else slack / camera.distance)
    return out


def frame(parts, margin=.04):
    """Middle and height of a picture that holds the parts from every level angle, with the width to height ratio it needs."""
    p = np.vstack([q.points for q in parts])
    lo, hi = p.min(0), p.max(0)
    middle = (lo + hi) / 2
    reach = np.hypot(p[:, 0] - middle[0], p[:, 2] - middle[2]).max()
    span = (hi[1] - lo[1]) * (1 + 2 * margin)
    return middle, span, 2 * reach * (1 + 2 * margin) / span


def morph_weights(terms):
    out = {}
    for term in terms:
        name, eq, value = term.rpartition('=')
        if not eq or not name or name in out or not np.isfinite(float(value)):
            raise ValueError(f'--morph needs NAME=number once per name, not {term!r}')
        out[name] = float(value)
    return out


def _angles(text):
    return [float(x) for x in text.split(',')]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('glb', type=Path)
    ap.add_argument('out', type=Path, help='folder for the pictures')
    ap.add_argument('--yaw', type=_angles, default=[0, 45, 90, 135, 180, 225, 270, 315], help='degrees, separated by commas')
    ap.add_argument('--pitch', type=_angles, default=[0], help='degrees from above, separated by commas')
    ap.add_argument('--pixels', type=int, default=900, help='picture height')
    ap.add_argument('--passes', default='mask,clay', help='any of ' + ','.join(PASSES))
    ap.add_argument('--only', action='append', default=[], help='part name or pattern; may be repeated')
    ap.add_argument('--hide', action='append', default=[], help='part name or pattern; may be repeated')
    ap.add_argument('--wire', action='append', default=[], help='draw the edges of these parts only, still hidden by the others')
    ap.add_argument('--morph', action='append', default=[], metavar='NAME=WEIGHT')
    ap.add_argument('--clip')
    ap.add_argument('--time', type=float, default=0.)
    ap.add_argument('--like', type=Path, help='views.json of an earlier round: the same cameras and picture size')
    ap.add_argument('--frame', type=_angles, help='x,y,z,height in metres of the middle and height of the picture; needs --width')
    ap.add_argument('--width', type=int, help='picture width; as wide as the figure needs when left out')
    ap.add_argument('--distance', type=float, help='camera distance in metres for perspective')
    ap.add_argument('--cull', choices=('file', 'back', 'none'), default='file')
    a = ap.parse_args()
    passes = set(a.passes.split(',')) | ({'wire'} if a.wire else set())
    if passes - set(PASSES):
        ap.error(f'unknown pass {sorted(passes - set(PASSES))}')
    if a.frame and (len(a.frame) != 4 or not a.width):
        ap.error('--frame needs four numbers and --width, or the picture would change with the model')
    model = PosedGLB(a.glb)
    pose = dict(morphs=morph_weights(a.morph), clip=a.clip, time=a.time)
    parts = model.parts(a.only, a.hide, **pose)
    wire = {p.name for p in model.parts(a.wire, a.hide, **pose)} if a.wire else None
    target, span, wide = frame(parts)
    if a.frame:
        target, span = np.array(a.frame[:3]), a.frame[3]
    size = (a.pixels, a.width or int(np.ceil(a.pixels * wide)))
    a.out.mkdir(parents=True, exist_ok=True)
    cameras = [Camera(target, span, yaw, pitch, size, a.distance) for yaw in a.yaw for pitch in a.pitch]
    if a.like:
        cameras = [Camera(v['target_m'], v['picture_height_m'], v['yaw_deg'], v['pitch_deg'], v['pixels'][::-1], v['distance_m'])
                   for v in json.loads(a.like.read_text())['views']]
    views = []
    for camera in cameras:
        name = f'yaw{camera.yaw:+07.1f}-pitch{camera.pitch:+05.1f}'
        got = draw(parts, camera, passes, a.cull, wire)
        files = {}
        for k in sorted(passes):
            path = a.out / f'{name}-{k}.{"npy" if k == "depth" else "png"}'
            if k == 'depth':
                np.save(path, got[k])
            else:
                Image.fromarray(got[k].astype(np.uint8) * 255 if got[k].dtype == bool else got[k]).save(path)
            files[k] = path.name
        views.append({'name': name, **camera.describe(), 'depth_plane_m': (camera.distance or 10 * camera.span) if 'depth' in passes else None,
                      'foreground_pixels': int(got['mask'].sum()), 'files': files})
    record = {'asset': a.glb.name, 'asset_sha256': hashlib.sha256(a.glb.read_bytes()).hexdigest(), 'pose': pose,
              'parts': [p.name for p in parts], 'triangles': sum(len(p.triangles) for p in parts), 'cull': a.cull, 'views': views}
    (a.out / 'views.json').write_text(json.dumps(record, indent=1) + '\n')
    print(json.dumps({'views': len(views), 'parts': len(parts), 'triangles': record['triangles'],
                      'frame': [*cameras[0].target.round(6).tolist(), round(cameras[0].span, 6)], 'pixels': views[0]['pixels']}))


if __name__ == '__main__':
    main()
