"""Small GLB files for the tests of this folder."""
import json
import struct

import numpy as np

SIZE = {1: 'SCALAR', 3: 'VEC3', 4: 'VEC4', 16: 'MAT4'}


def write(path, nodes, meshes, skins=None, animations=None, materials=None, scene=None):
    """`meshes` and the others are plain glTF, but any NumPy array inside them is stored and replaced by its accessor."""
    blob, views, accessors = bytearray(), [], []

    def store(a):
        a = np.asarray(a)
        a = a.astype('<f4') if a.dtype.kind == 'f' else a.astype('<u4')
        table = a.reshape(len(a), -1) if a.ndim > 1 else a[:, None]
        views.append({'buffer': 0, 'byteOffset': len(blob), 'byteLength': a.nbytes})
        accessors.append({'bufferView': len(views) - 1, 'componentType': 5126 if a.dtype.kind == 'f' else 5125, 'count': len(a),
                          'type': SIZE[table.shape[1]], 'min': table.min(0).tolist(), 'max': table.max(0).tolist()})
        blob.extend(a.tobytes())
        return len(accessors) - 1

    def walk(x):
        if isinstance(x, np.ndarray):
            return store(x)
        if isinstance(x, dict):
            return {k: walk(v) for k, v in x.items()}
        return [walk(v) for v in x] if isinstance(x, (list, tuple)) else x
    child = {c for n in nodes for c in n.get('children', ())}
    doc = {'asset': {'version': '2.0'}, 'scene': 0, 'scenes': [{'nodes': [i for i in range(len(nodes)) if i not in child] if scene is None else scene}], 'nodes': nodes}
    for key, value in (('meshes', meshes), ('skins', skins), ('animations', animations), ('materials', materials)):
        if value:
            doc[key] = walk(value)
    doc.update(buffers=[{'byteLength': len(blob)}], bufferViews=views, accessors=accessors)
    text = json.dumps(doc).encode()
    text += b' ' * (-len(text) % 4)
    body = struct.pack('<I4s', len(text), b'JSON') + text + struct.pack('<I4s', len(blob), b'BIN\0') + blob
    path.write_bytes(struct.pack('<4sII', b'glTF', 2, 12 + len(body)) + body)
    return path


def ellipsoid(radii=(1., 1., 1.), rows=24, around=48):
    """Closed, outward turned, y up."""
    a, b = np.linspace(0, np.pi, rows + 1)[1:-1], np.arange(around) * 2 * np.pi / around
    ring = np.stack([np.sin(a)[:, None] * np.sin(b), np.repeat(np.cos(a)[:, None], around, 1), np.sin(a)[:, None] * np.cos(b)], 2).reshape(-1, 3)
    p = np.vstack([ring, [[0, 1, 0], [0, -1, 0]]]) * radii
    i, j = np.arange(around), np.roll(np.arange(around), -1)
    f = [np.c_[k * around + i, (k + 1) * around + i, (k + 1) * around + j] for k in range(rows - 2)]
    f += [np.c_[k * around + i, (k + 1) * around + j, k * around + j] for k in range(rows - 2)]
    last = (rows - 2) * around
    f += [np.c_[np.full(around, len(ring)), i, j], np.c_[last + i, np.full(around, len(ring) + 1), last + j]]
    return p, np.vstack(f)
