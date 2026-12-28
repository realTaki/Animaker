"""Read, pose, edit, write and draw GLB files with NumPy only.

Shared by Q10/e2/second-run, Q10/e3 and both second runs in Q9. The picture maker is a plain z-buffer
on the CPU: no browser or graphics card is involved, so repeated runs are equal.
"""
import json
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'base' / 'qa'))
from mesh_report import _local  # noqa: E402

KIND = {5120: 'i1', 5121: 'u1', 5122: '<i2', 5123: '<u2', 5125: '<u4', 5126: '<f4'}
WIDE = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4, 'MAT4': 16}


class File:
    """A GLB held in memory. Accessors are read as arrays; new ones can be appended and the file saved."""

    def __init__(self, path):
        raw, at = Path(path).read_bytes(), 12
        while at < len(raw):
            n, kind = struct.unpack_from('<I4s', raw, at)
            if kind == b'JSON':
                self.doc = json.loads(raw[at + 8:at + 8 + n])
            elif kind == b'BIN\0':
                self.bin = bytearray(raw[at + 8:at + 8 + n])
            at += 8 + n
        self.nodes = self.doc['nodes']
        self.parent = {c: n for n, node in enumerate(self.nodes) for c in node.get('children', ())}
        self.id = {}
        for n, node in enumerate(self.nodes):
            self.id.setdefault(node.get('name'), n)

    def _raw(self, view, offset, count, kind, wide):
        b, t = self.doc['bufferViews'][view], np.dtype(kind)
        start, step = b.get('byteOffset', 0) + offset, b.get('byteStride', t.itemsize * wide)
        return np.ndarray((count, wide), t, self.bin, start, (step, t.itemsize)).copy()

    def get(self, i):
        a = self.doc['accessors'][i]
        kind, wide = KIND[a['componentType']], WIDE[a['type']]
        out = self._raw(a['bufferView'], a.get('byteOffset', 0), a['count'], kind, wide) if 'bufferView' in a else np.zeros((a['count'], wide), kind)
        if 'sparse' in a:
            s = a['sparse']
            at = self._raw(s['indices']['bufferView'], s['indices'].get('byteOffset', 0), s['count'], KIND[s['indices']['componentType']], 1)[:, 0]
            out[at] = self._raw(s['values']['bufferView'], s['values'].get('byteOffset', 0), s['count'], kind, wide)
        if a.get('normalized'):
            out = np.maximum(out / float(np.iinfo(kind).max), -1)
        return out if a['componentType'] in (5121, 5123, 5125) and not a.get('normalized') else out.astype(float)

    def add(self, values, integer=False):
        """Append float32 (or uint32) data and return its accessor number."""
        v = np.asarray(values, '<u4' if integer else '<f4')
        v = v[:, None] if v.ndim == 1 else v
        self.bin += b'\0' * (-len(self.bin) % 4)
        self.doc['bufferViews'].append({'buffer': 0, 'byteOffset': len(self.bin), 'byteLength': v.nbytes})
        self.bin += v.tobytes()
        self.doc['accessors'].append({'bufferView': len(self.doc['bufferViews']) - 1, 'componentType': 5125 if integer else 5126, 'count': len(v),
                                      'type': {1: 'SCALAR', 2: 'VEC2', 3: 'VEC3', 4: 'VEC4'}[v.shape[1]], 'min': v.min(0).tolist(), 'max': v.max(0).tolist()})
        return len(self.doc['accessors']) - 1

    def save(self, path):
        self.bin += b'\0' * (-len(self.bin) % 4)
        self.doc['buffers'][0]['byteLength'] = len(self.bin)
        text = json.dumps(self.doc, separators=(',', ':')).encode()
        text += b' ' * (-len(text) % 4)
        Path(path).write_bytes(struct.pack('<4sII', b'glTF', 2, 28 + len(text) + len(self.bin)) + struct.pack('<I4s', len(text), b'JSON') + text
                               + struct.pack('<I4s', len(self.bin), b'BIN\0') + self.bin)

    def parts(self, want=lambda name: True):
        """(node number, name, primitive) of every triangle part whose node name is wanted."""
        return [(n, node.get('name') or f'node {n}', p) for n, node in enumerate(self.nodes) if 'mesh' in node and want(node.get('name') or f'node {n}')
                for p in self.doc['meshes'][node['mesh']]['primitives']]

    def triangles(self, part):
        return self.get(part['indices']).reshape(-1, 3).astype(int) if 'indices' in part else np.arange(self.doc['accessors'][part['attributes']['POSITION']]['count']).reshape(-1, 3)

    def world(self, turn={}):
        """World matrix of every node. `turn` maps a node number to a function that changes its local matrix."""
        out = {}

        def place(n):
            if n not in out:
                m = _local(self.nodes[n])
                m = turn[n](m) if n in turn else m
                out[n] = place(self.parent[n]) @ m if n in self.parent else m
            return out[n]
        for n in range(len(self.nodes)):
            place(n)
        return out

    def weights(self, node, part):
        """Joint node numbers and weights per vertex."""
        at, joints = part['attributes'], np.array(self.doc['skins'][self.nodes[node]['skin']]['joints'])
        sets = range(sum(k.startswith('JOINTS_') for k in at))
        w = np.hstack([self.get(at[f'WEIGHTS_{s}']) for s in sets]).astype(float)
        return joints[np.hstack([self.get(at[f'JOINTS_{s}']) for s in sets]).astype(int)], w / w.sum(1, keepdims=True)

    def matrices(self, node, part, world):
        """One 4x4 matrix per vertex: what a viewer applies to a rest position."""
        n = self.doc['accessors'][part['attributes']['POSITION']]['count']
        if 'skin' not in self.nodes[node]:
            return np.broadcast_to(world[node], (n, 4, 4))
        skin = self.doc['skins'][self.nodes[node]['skin']]
        bind = self.get(skin['inverseBindMatrices']).reshape(-1, 4, 4).transpose(0, 2, 1)
        move = np.zeros((len(self.nodes), 4, 4))
        for j, b in zip(skin['joints'], bind):
            move[j] = world[j] @ b
        joints, w = self.weights(node, part)
        return np.einsum('vj,vjab->vab', w, move[joints])

    def posed(self, node, part, world, morphs=(), normals=False):
        """Positions (and normals) as a viewer shows them. `morphs` lists (target number, weight)."""
        v = self.get(part['attributes']['POSITION'])
        for k, w in morphs:
            v = v + w * self.get(part['targets'][k]['POSITION'])
        m = self.matrices(node, part, world)
        out = np.einsum('vab,vb->va', m[:, :3, :3], v) + m[:, :3, 3]
        if not normals:
            return out
        n = np.einsum('vab,vb->va', np.linalg.inv(m[:, :3, :3]).transpose(0, 2, 1), self.get(part['attributes']['NORMAL']))
        return out, unit(n)


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-30)


def vertex_normals(v, tri, group=None):
    """Angle-weighted normals. Vertices with the same `group` number share one."""
    group = np.arange(len(v)) if group is None else group
    p, out = v[tri], np.zeros((group.max() + 1, 3))
    n = unit(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]))
    for k in range(3):
        a, b = unit(p[:, (k + 1) % 3] - p[:, k]), unit(p[:, (k + 2) % 3] - p[:, k])
        np.add.at(out, group[tri[:, k]], n * np.arccos(np.clip((a * b).sum(1), -1, 1))[:, None])
    return unit(out)[group]


def weld(v, tolerance=1e-6):
    return np.unique(np.round(v / tolerance).astype(np.int64), axis=0, return_inverse=True)[1].reshape(-1)


class Camera:
    """Looks at `target` from `yaw` degrees round (0 is the front, 90 her left side) and `pitch` degrees up.
    `span` is the height of the picture in metres at the target. With `distance` it has perspective."""

    def __init__(self, target, span, yaw=0, pitch=0, size=(512, 512), distance=None):
        a, e = np.radians([yaw, pitch])
        back = np.array([np.sin(a) * np.cos(e), np.sin(e), np.cos(a) * np.cos(e)])
        right = np.array([np.cos(a), 0, -np.sin(a)])
        self.axes, self.target, self.size, self.scale, self.distance = np.array([right, np.cross(back, right), back]), np.asarray(target, float), size, size[0] / span, distance

    def __call__(self, v):
        """Pixel x, pixel y (down) and nearness: larger is closer, linear in the picture."""
        q = (v - self.target) @ self.axes.T
        k = 1 if self.distance is None else self.distance / (self.distance - q[:, 2])
        near = q[:, 2] if self.distance is None else self.distance * k
        s = self.scale * k
        return np.c_[self.size[1] / 2 + q[:, 0] * s, self.size[0] / 2 - q[:, 1] * s, near]

    def depth(self, near):
        """Metres towards the camera from the target plane."""
        return near if self.distance is None else self.distance - self.distance ** 2 / near


def spread(first, count):
    """0-based item numbers for groups of `count`, plus the group of each."""
    group = np.repeat(np.arange(len(count)), count)
    return group, np.arange(len(group)) - np.repeat(np.cumsum(count) - count, count) + first[group]


def raster(xyz, tri, size, cull=None, chunk=1_000_000):
    """Nearest triangle and its corner weights at every pixel centre; triangle -1 is empty.
    cull='back' drops triangles that face away, cull='front' those that face the camera."""
    h, w = size
    p = xyz[tri]
    area = (p[:, 1, 0] - p[:, 0, 0]) * (p[:, 2, 1] - p[:, 0, 1]) - (p[:, 1, 1] - p[:, 0, 1]) * (p[:, 2, 0] - p[:, 0, 0])
    lo = np.maximum(np.ceil(p[:, :, :2].min(1) - .5), 0).astype(int)
    hi = np.minimum(np.floor(p[:, :, :2].max(1) - .5), [w - 1, h - 1]).astype(int)
    # y points down, so a triangle that faces the camera has negative area.
    ok = (np.abs(area) > 1e-12) & (hi >= lo).all(1) & (True if cull is None else area < 0 if cull == 'back' else area > 0)
    ids = np.flatnonzero(ok)
    near, best, bary = np.full(h * w, -np.inf), np.full(h * w, -1), np.zeros((h * w, 3))
    # Rows of each triangle, then the stretch of pixel centres inside it on that row.
    which, y = spread(lo[ids, 1], hi[ids, 1] - lo[ids, 1] + 1)
    t = ids[which]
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
    t, y = t[ok], y[ok]
    x0 = np.maximum(np.ceil(left[ok] - .5 - 1e-7), 0).astype(int)
    x1 = np.minimum(np.floor(right[ok] - .5 + 1e-7), w - 1).astype(int)
    ok = x1 >= x0
    t, y, x0, count = t[ok], y[ok], x0[ok], (x1 - x0 + 1)[ok]
    total, start = np.cumsum(count), 0
    while start < len(t):
        stop = max(start + 1, int(np.searchsorted(total, (total[start - 1] if start else 0) + chunk)))
        g, x = spread(x0[start:stop], count[start:stop])
        tt, yy = t[start:stop][g], y[start:stop][g]
        a, b, d = p[tt, 0], p[tt, 1], p[tt, 2]
        px, py, s = x + .5, yy + .5, area[tt]
        u = ((d[:, 0] - b[:, 0]) * (py - b[:, 1]) - (d[:, 1] - b[:, 1]) * (px - b[:, 0])) / s
        v = ((a[:, 0] - d[:, 0]) * (py - d[:, 1]) - (a[:, 1] - d[:, 1]) * (px - d[:, 0])) / s
        z, at = u * a[:, 2] + v * b[:, 2] + (1 - u - v) * d[:, 2], yy * w + x
        ahead = np.flatnonzero(z > near[at])
        order = ahead[np.lexsort((z[ahead], at[ahead]))]
        if len(order):
            pick = order[np.r_[np.flatnonzero(np.diff(at[order])), len(order) - 1]]
            near[at[pick]], best[at[pick]], bary[at[pick]] = z[pick], tt[pick], np.c_[u[pick], v[pick], 1 - u[pick] - v[pick]]
        start = stop
    return best.reshape(h, w), bary.reshape(h, w, 3), near.reshape(h, w)


def blend(values, tri, hit, bary, near=None):
    """Per-pixel mix of vertex values. Give `near` when the camera has perspective."""
    f = np.maximum(hit, 0)
    return np.einsum('hwk,hwkc->hwc', bary, values[tri[f]])


def join(meshes):
    """Many (v, tri) as one, with the part number of every triangle."""
    at = np.cumsum([0] + [len(v) for v, _ in meshes])
    return np.vstack([v for v, _ in meshes]), np.vstack([t + a for (_, t), a in zip(meshes, at)]), np.repeat(np.arange(len(meshes)), [len(t) for _, t in meshes])
