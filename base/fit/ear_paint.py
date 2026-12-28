"""Colour for a head with grown ears (ear_shell.py), and a GLB of it with one texture.

A head that was painted from level pictures (paint_views.py) carries a flat drawing of each ear. It is taken out before the
real ear goes on, otherwise two ears show. The front of the real ear then takes the side picture, straight from the side; its
back takes the colour of the head around it, because no level picture shows it well.
"""
import io
import json
import struct
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

from ear_shell import inside_loop
from paint_views import spread

RIM = 4  # first ring of ear_shell that the side picture shows
ENLARGE = 4  # texture pixels per pixel of the side picture


def ear_offset(loop, rgb, height, slide):
    """(dy, dz) from the traced ear to the ear in the picture from the other side: where the traced outline meets most ink.
    AI pictures seldom put both ears at the same place."""
    grey = rgb.astype(float).mean(-1)
    ink = ndi.gaussian_filter(np.maximum(ndi.gaussian_filter(grey, 6) - grey, 0), 1.2)
    p = np.concatenate([loop + (np.roll(loop, -1, 0) - loop) * t for t in (0, 1 / 3, 2 / 3)])
    p = p[p[:, 1] < loop[:, 1].max() - .3 * np.ptp(loop[:, 1])]  # the front edge is hardly drawn
    tries = [(a, b) for a in np.arange(-.05, .05, .004) * height for b in np.arange(-.14, .14, .004) * height]
    return max(tries, key=lambda q: ndi.map_coordinates(ink, [p[:, 0] + q[0], p[:, 1] + q[1] - slide], order=1).mean())


def without_ears(colour, x, y, z, loop, offset=(0, 0), margin=(1.13, 1.22)):
    """Colour grid [height, turn, 3] of a head without its painted ears: the traced outer `loop`, a little enlarged, on both
    sides, and on the side x < 0 also at `offset` (from `ear_offset`)."""
    middle = (loop.min(0) + loop.max(0)) / 2
    wide, at = middle + (loop - middle) * margin, np.stack([y, z], -1).reshape(-1, 2)
    here, there = (inside_loop(at, wide + shift).reshape(x.shape) for shift in (np.zeros(2), np.array(offset)))
    return spread(colour, np.where(x > 0, here, here | there) & (np.abs(x) > .2 * np.abs(x).max()))


def _grid_place(s, p, levels, around):
    """Row and column of points on the colour grid of a HeadSurface; columns run on across the front within one triangle."""
    d = p - s.centre
    far = np.linalg.norm(d, axis=-1)
    row = (np.arccos(np.clip(-d[..., 1] / far, -1, 1)) - s.up[0]) / (s.up[-1] - s.up[0]) * (levels - 1)
    col = (np.degrees(np.arctan2(d[..., 0], d[..., 2])) % 360) / 360 * around
    pole = np.hypot(d[..., 0], d[..., 2]) < 1e-3 * far
    first = np.where(pole[:, 0], col[:, 1], col[:, 0])[:, None]
    col = first + (col - first + around / 2) % around - around / 2
    rest = np.where(pole, 0, col).sum(1, keepdims=True) / np.maximum((~pole).sum(1, keepdims=True), 1)
    return np.clip(row, 0, levels - 1), np.where(pole, rest, col)


def write_head(path, v, tri, part, s, colour, side, loop, size=(2048, 1024)):
    """Write a head with ears: `v`, `tri`, `part` from `add_ears`; `s` the HeadSurface that `colour` [height, turn, 3] belongs
    to; `side` = (rgb, slide) of the picture in which `loop` was traced. y up, 1 unit = the kept height, one JPEG texture."""
    levels, around = colour.shape[:2]
    rgb, slide = side
    pad = -(-around // 24)
    wrapped = np.concatenate([colour[:, -pad:], colour, colour[:, :pad]], 1).clip(0, 255).astype(np.uint8)
    wide = round(size[0] * (around + 2 * pad) / around)
    # seen from +x, columns run against z
    where = np.stack([loop[:, 0], -loop[:, 1] - slide], 1)
    (top, left), (bottom, right) = np.floor(where.min(0)).astype(int) - 6, np.ceil(where.max(0)).astype(int) + 7
    if min(top, left) < 0 or bottom > rgb.shape[0] or right > rgb.shape[1]:
        raise ValueError('the traced ear touches the edge of its picture')
    patch = np.asarray(rgb)[top:bottom, left:right]
    paper = ~inside_loop(np.stack(np.mgrid[top:bottom, left:right], -1).reshape(-1, 2), where).reshape(patch.shape[:2])
    near = ndi.distance_transform_edt(paper, return_distances=False, return_indices=True)
    patch = Image.fromarray(patch[near[0], near[1]].astype(np.uint8))  # or the paper shows along the rim
    patch = patch.resize((patch.width * ENLARGE, patch.height * ENLARGE), Image.LANCZOS)
    sheet = Image.new('RGB', (wide, size[1] + 8 + patch.height), tuple(int(c) for c in colour.mean((0, 1))))
    sheet.paste(Image.fromarray(wrapped).resize((wide, size[1]), Image.LANCZOS), (0, 0))
    sheet.paste(patch, (0, size[1] + 8))

    p = v[tri]
    row, col = _grid_place(s, p, levels, around)
    uv = np.stack([(col + pad + .5) / (around + 2 * pad) * wide, (row + .5) / levels * size[1]], -1)
    front = (part[tri] >= 0).all(1) & (part[tri] % 100 >= RIM).all(1)
    flat = np.stack([-p[..., 2] - slide - left + .5, p[..., 1] - top + .5], -1) * ENLARGE + [0, size[1] + 8]
    uv = np.where(front[:, None, None], flat, uv) / sheet.size

    normal = np.zeros_like(v)
    across = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    for k in range(3):
        np.add.at(normal, tri[:, k], across)
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    # a point is stored once for every place it has in the texture
    keys, index = np.unique(np.c_[tri.reshape(-1), np.round(uv.reshape(-1, 2) * 65536)], axis=0, return_inverse=True)
    own = keys[:, 0].astype(int)
    flip = np.array([1, -1, 1])
    faces = index.reshape(-1, 3)
    middle = (v - [0, 0, s.centre[2]]) * flip / s.height
    if np.einsum('ij,ij->i', middle[tri[:, 0]], np.cross(middle[tri[:, 1]], middle[tri[:, 2]])).sum() < 0:
        faces = faces[:, ::-1]
    if (normal * (v - s.centre)).sum() < 0:
        normal = -normal
    write_glb(path, middle[own], (normal * flip)[own], keys[:, 1:] / 65536, faces, sheet)


def write_glb(path, points, normals, uv, faces, picture):
    """One mesh with one JPEG texture."""
    b = io.BytesIO()
    picture.save(b, 'JPEG', quality=92)
    image = b.getvalue()
    arrays = [points.astype('<f4'), normals.astype('<f4'), uv.astype('<f4'), faces.astype('<u4')]
    blocks = [a.tobytes() for a in arrays] + [image + b' ' * (-len(image) % 4)]
    starts = np.r_[0, np.cumsum([len(x) for x in blocks])].tolist()
    doc = {'asset': {'version': '2.0'}, 'scene': 0, 'scenes': [{'nodes': [0]}], 'nodes': [{'mesh': 0, 'name': 'head'}],
           'meshes': [{'primitives': [{'attributes': {'POSITION': 0, 'NORMAL': 1, 'TEXCOORD_0': 2}, 'indices': 3, 'material': 0}]}],
           'materials': [{'pbrMetallicRoughness': {'metallicFactor': 0, 'roughnessFactor': 1, 'baseColorTexture': {'index': 0}}}],
           'textures': [{'source': 0, 'sampler': 0}], 'samplers': [{'wrapS': 33071, 'wrapT': 33071, 'magFilter': 9729, 'minFilter': 9987}],
           'images': [{'bufferView': 4, 'mimeType': 'image/jpeg'}], 'buffers': [{'byteLength': starts[-1]}],
           'bufferViews': [{'buffer': 0, 'byteOffset': a, 'byteLength': len(x)} for a, x in zip(starts, blocks[:4] + [image])],
           'accessors': [{'bufferView': i, 'componentType': 5125 if i == 3 else 5126, 'count': a.size if i == 3 else len(a),
                          'type': ('VEC3', 'VEC3', 'VEC2', 'SCALAR')[i]} for i, a in enumerate(arrays)]}
    doc['accessors'][0].update(min=arrays[0].min(0).tolist(), max=arrays[0].max(0).tolist())
    text = json.dumps(doc).encode()
    text += b' ' * (-len(text) % 4)
    body = b''.join(blocks)
    chunks = struct.pack('<I4s', len(text), b'JSON') + text + struct.pack('<I4s', len(body), b'BIN\0') + body
    Path(path).write_bytes(struct.pack('<4sII', b'glTF', 2, 12 + len(chunks)) + chunks)
