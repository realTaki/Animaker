"""Draw the modeling-method figure: python tools/qa/draw-modeling-methods.py OUT.png"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'researches/Q7/e2'), str(ROOT / 'base/fit')]
from run import EARS, NOSE, panel  # noqa: E402
from section_rows import loft, rows_from_views  # noqa: E402

S = 300
NODE = """
import {demoHair,demoCoat,limb,bumpyFace,splitBox} from './tools/qa/modeling-samples.mjs';
import {bendWeight,bendCorrection,skin} from './base/rig/bend-correction.mjs';
import {softNormals} from './base/drawing/soft-normals.mjs';
import {outlineShell} from './base/drawing/outline-shell.mjs';
const h=demoHair(),c=demoCoat(),l=limb(bendWeight),f=bumpyFace(),b=splitBox(),x=[1,0,0],a=-Math.PI*.6;
const fix=bendCorrection(l.points,l.weights,x,a),pose=o=>l.points.map((p,i)=>skin(p.map((v,k)=>v+o*fix[i][k]),l.weights[i],x,a));
console.log(JSON.stringify({locks:h.solids.map(d=>[d.vertices,d.faces]),coat:[c.sheet.vertices,c.sheet.faces],body:c.body,
 limb:[pose(0),pose(1),l.faces],face:[f.positions,f.faces,f.normals,softNormals(f.positions,f.normals,f.proxy)],
 box:[b.positions,b.triangles,b.positions.map((p,i)=>p.map((v,k)=>v+.05*b.normals[i][k])),outlineShell(b.positions,b.triangles,()=>.05).positions]}));
"""


def look(points, yaw, pitch=0):
    a, b = np.radians([yaw, pitch])
    x, y, z = np.asarray(points, float).T
    x, z = x * np.cos(a) - z * np.sin(a), x * np.sin(a) + z * np.cos(a)
    return np.stack([x, y * np.cos(b) - z * np.sin(b), y * np.sin(b) + z * np.cos(b)], 1)


def draw(parts, yaw, center, span, pitch=0, light=(.45, .5, .74)):
    """Small z-buffer renderer with two tones and lines where the part changes."""
    depth, part, image = np.full((S, S), -np.inf), np.zeros((S, S), int), np.full((S, S, 3), 255.)
    light = np.array(light) / np.linalg.norm(light)
    for n, (v, faces, color, normals, inside_out) in enumerate(parts, 1):
        v = look(np.asarray(v, float) - center, yaw, pitch)
        q = np.stack([S / 2 + v[:, 0] / span * S, S / 2 - v[:, 1] / span * S], 1)
        nv = look(normals, yaw, pitch) if normals is not None else None
        for f in faces:
            for tri in ([f[0], f[i], f[i + 1]] for i in range(1, len(f) - 1)):
                (ax, ay), (bx, by), (cx, cy) = q[tri]
                area = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
                if (area >= 0) != inside_out or abs(area) < 1e-9:  # image y points down
                    continue
                x0, x1 = max(0, int(min(ax, bx, cx))), min(S, int(max(ax, bx, cx)) + 2)
                y0, y1 = max(0, int(min(ay, by, cy))), min(S, int(max(ay, by, cy)) + 2)
                if x0 >= x1 or y0 >= y1:
                    continue
                X, Y = np.meshgrid(np.arange(x0, x1) + .5, np.arange(y0, y1) + .5)
                w = np.stack([(cx - bx) * (Y - by) - (cy - by) * (X - bx), (ax - cx) * (Y - cy) - (ay - cy) * (X - cx), (bx - ax) * (Y - ay) - (by - ay) * (X - ax)]) / area
                z = np.tensordot(v[tri, 2], w, 1)
                hit = (w >= 0).all(0) & (z > depth[y0:y1, x0:x1])
                if not hit.any():
                    continue
                if nv is None:
                    m = np.cross(v[tri[1]] - v[tri[0]], v[tri[2]] - v[tri[0]])
                    shade = np.full(hit.shape, m @ light)
                else:
                    shade = np.tensordot(nv[tri] @ light, w, 1)
                tone = np.where(shade > 0, 1, .72)[..., None] * np.array(color) if not inside_out else np.broadcast_to(np.array(color, float), (*hit.shape, 3))
                depth[y0:y1, x0:x1][hit], part[y0:y1, x0:x1][hit], image[y0:y1, x0:x1][hit] = z[hit], n, tone[hit]
    line = np.zeros((S, S), bool)
    line[1:] |= part[1:] != part[:-1]
    line[:, 1:] |= part[:, 1:] != part[:, :-1]
    image[line] = (60, 45, 45)
    return Image.fromarray(image.astype(np.uint8))


def smooth(v, faces):
    v, n = np.asarray(v, float), np.zeros((len(v), 3))
    for f in faces:
        m = np.cross(v[f[1]] - v[f[0]], v[f[2]] - v[f[0]])
        n[f] += m
    return n / np.maximum(np.linalg.norm(n, axis=1), 1e-12)[:, None]


def main(out):
    data = json.loads(subprocess.run(['node', '--input-type=module', '-e', NODE], cwd=ROOT, check=True, capture_output=True, text=True).stdout)
    rows, ridge = rows_from_views(panel(0), panel(90), [EARS], [NOSE], 2)
    k = .076 / rows[:, 1].max()
    to_y = lambda r: r * np.array([-1] + [1] * (r.shape[1] - 1)) + np.array([140] + [0] * (r.shape[1] - 1))
    v, faces = loft(to_y(rows) * k, ridge=to_y(ridge) * k, levels=80, around=72)
    skin_tone, hair, gray = (250, 224, 208), (244, 214, 140), (190, 196, 210)
    head = (v, faces, skin_tone, smooth(v, faces), False)
    locks = [(*d, tuple(np.array(hair) * (1 - .1 * (i % 3))), smooth(*d), False) for i, d in enumerate(data['locks'])]
    body = []
    for c in data['body']:
        t = np.linspace(0, 1, 9)
        a, b, r = np.array(c['a']), np.array(c['b']), c['r']
        w, g = loft(np.column_stack([a[1] * (1 - t) + b[1] * t, np.full(9, r), np.full(9, r), np.full(9, -r)]), 1, 12, 24)
        u = (a[1] - w[:, 1]) / (a[1] - b[1])
        w = w + np.outer(1 - u, a * [1, 0, 1]) + np.outer(u, b * [1, 0, 1])
        body.append((w, g, skin_tone, smooth(w, g), False))
    coat, (plain, fixed, tube), face, box = data['coat'], data['limb'], data['face'], data['box']
    boxed = lambda p: [(box[0], box[1], gray, None, False), (p, [t[::-1] for t in box[1]], (40, 30, 35), None, False)]
    at = (0, -.03, 0)
    tiles = [
        ('head from 20 rows of 3 numbers', draw([head], 35, at, .34)),
        ('22 separate locks, front', draw([head, *locks], 35, at, .34)),
        ('22 separate locks, back', draw([head, *locks], 200, at, .34)),
        ('cloth between two edge lines', draw([*body, (*coat, gray, smooth(*coat), False)], 30, (0, .25, 0), .66, 12, (1, .1, .3))),
        ('outline: split corners tear', draw(boxed(box[2]), 32, (0, 0, 0), 2, 28)),
        ('face: real normals', draw([(face[0], face[1], skin_tone, face[2], False)], 0, (0, 0, 0), .26, 0, (.9, 0, .44))),
        ('face: borrowed smooth normals', draw([(face[0], face[1], skin_tone, face[3], False)], 0, (0, 0, 0), .26, 0, (.9, 0, .44))),
        ('108 deg bend: plain skinning', draw([(plain, tube, skin_tone, smooth(plain, tube), False)], 90, (0, -.06, -.06), .42)),
        ('108 deg bend: corrected', draw([(fixed, tube, skin_tone, smooth(fixed, tube), False)], 90, (0, -.06, -.06), .42)),
        ('outline: shared direction', draw(boxed(box[3]), 32, (0, 0, 0), 2, 28)),
    ]
    board = Image.new('RGB', (5 * S, 2 * (S + 20)), 'white')
    for i, (name, tile) in enumerate(tiles):
        x, y = i % 5 * S, i // 5 * (S + 20)
        board.paste(tile, (x, y + 20))
        ImageDraw.Draw(board).text((x + 8, y + 5), name, fill='black')
    board.quantize(64, Image.Quantize.FASTOCTREE).save(out)


if __name__ == '__main__':
    main(sys.argv[1])
