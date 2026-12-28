"""Read the meshes of a binary FBX: positions in world space, triangles, material slot and names."""
import struct
import zlib

import numpy as np


def _nodes(data, at, end, wide):
    out, size = [], 25 if wide else 13
    while at < end:
        stop, count, _, n = struct.unpack_from('<QQQB' if wide else '<IIIB', data, at)
        if stop == 0:
            break
        name, k, props = data[at + size:at + size + n].decode(), at + size + n, []
        for _ in range(count):
            kind, k = chr(data[k]), k + 1
            if kind in 'YCIFDL':
                f = '<' + {'Y': 'h', 'C': '?', 'I': 'i', 'F': 'f', 'D': 'd', 'L': 'q'}[kind]
                props.append(struct.unpack_from(f, data, k)[0])
                k += struct.calcsize(f)
            elif kind in 'SR':
                n = struct.unpack_from('<I', data, k)[0]
                props.append(data[k + 4:k + 4 + n])
                k += 4 + n
            else:  # an array: f d l i b
                length, packed, n = struct.unpack_from('<III', data, k)
                raw = data[k + 12:k + 12 + n]
                props.append(np.frombuffer(zlib.decompress(raw) if packed else raw, {'f': '<f4', 'd': '<f8', 'l': '<i8', 'i': '<i4', 'b': 'i1'}[kind], length))
                k += 12 + n
        out.append((name, props, _nodes(data, k, stop, wide)))
        at = stop
    return out


def _kids(node, name):
    return [n for n in node[2] if n[0] == name]


def _turn(degrees):
    x, y, z = np.radians(degrees)
    cx, sx, cy, sy, cz, sz = np.cos(x), np.sin(x), np.cos(y), np.sin(y), np.cos(z), np.sin(z)
    return np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]]) @ np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]]) @ np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])


def read_fbx(path):
    """Name -> {points, triangles, slot, materials}. Handles plain translate/rotate/scale transforms only."""
    data = path.read_bytes()
    if data[:18] != b'Kaydara FBX Binary':
        raise ValueError('not a binary FBX')
    version = struct.unpack_from('<I', data, 23)[0]
    top = {n[0]: n for n in _nodes(data, 27, len(data), version >= 7500)}
    objects = {n[1][0]: n for n in top['Objects'][2]}
    up = {}
    for _, p, _ in top['Connections'][2]:
        if p[0] == b'OO':
            up.setdefault(p[1], []).append(p[2])

    def world(i):
        local, total = {}, np.eye(4)
        for block in _kids(objects[i], 'Properties70'):
            local = {p[1][0]: p[1][4:] for p in block[2]}
        for key in (b'PreRotation', b'PostRotation', b'GeometricTranslation', b'GeometricRotation', b'RotationPivot', b'ScalingPivot', b'RotationOffset'):
            if np.any(np.abs(local.get(key, [0])) > 1e-9):
                raise ValueError(f'unsupported transform {key}')
        total[:3, :3] = _turn(local.get(b'Lcl Rotation', (0, 0, 0))) * np.array(local.get(b'Lcl Scaling', (1, 1, 1)))
        total[:3, 3] = local.get(b'Lcl Translation', (0, 0, 0))
        parent = [q for q in up.get(i, []) if q in objects and objects[q][0] == 'Model']
        return world(parent[0]) @ total if parent else total

    out = {}
    for i, node in objects.items():
        if node[0] != 'Geometry' or not _kids(node, 'Vertices'):
            continue
        owners = [q for q in up.get(i, []) if q in objects and objects[q][0] == 'Model']
        if not owners:
            continue
        model = owners[0]
        v = _kids(node, 'Vertices')[0][1][0].reshape(-1, 3)
        index = _kids(node, 'PolygonVertexIndex')[0][1][0]
        layer = _kids(node, 'LayerElementMaterial')
        slots = _kids(layer[0], 'Materials')[0][1][0] if layer else np.zeros(1, int)
        tri, slot, start = [], [], 0
        for n, stop in enumerate(np.flatnonzero(index < 0) + 1):
            f = [int(q) if q >= 0 else int(~q) for q in index[start:stop]]
            tri += [[f[0], f[k], f[k + 1]] for k in range(1, len(f) - 1)]
            slot += [int(slots[n if len(slots) > 1 else 0])] * (len(f) - 2)
            start = stop
        m = world(model)
        out[objects[model][1][1].split(b'\0')[0].decode()] = {
            'points': v @ m[:3, :3].T + m[:3, 3], 'triangles': np.array(tri), 'slot': np.array(slot),
            'materials': [objects[a][1][1].split(b'\0')[0].decode() for a, b in up.items() if model in b and objects.get(a, ('',))[0] == 'Material']}
    return out
