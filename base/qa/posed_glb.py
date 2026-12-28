"""Read a GLB the way a viewer shows it: node transforms, skin, morph weights, turned joints or a moment of a clip.

    model = PosedGLB('model.glb')
    for part in model.parts(morphs={'Blink': .5}):
        part.name, part.points, part.triangles      # metres, one shared world frame

One reader for the checks in this folder and for new experiments. Archived experiments keep their own copies, because
their manifests pin the exact bytes. `mesh_report.read_glb` gives the same points for a file at rest.
"""
from dataclasses import dataclass
from fnmatch import fnmatchcase

import numpy as np

try:
    from topology_gate import GLB, WIDTH
except ImportError:  # imported as a package module
    from .topology_gate import GLB, WIDTH

KIND = {5120: '<i1', 5121: '<u1', 5122: '<i2', 5123: '<u2', 5125: '<u4', 5126: '<f4'}


@dataclass
class Part:
    name: str  # node name and primitive number; a second node of the same name is called Name#17/0 after its node number
    points: np.ndarray
    triangles: np.ndarray
    two_sided: bool = False  # what the material says; a viewer hides the back of the other parts


def quaternion_matrix(q):
    x, y, z, w = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def node_matrix(node):
    """A node's own 4x4 matrix, from `matrix` or from translation, rotation and scale."""
    if 'matrix' in node:
        return np.array(node['matrix'], float).reshape(4, 4).T
    m = np.eye(4)
    m[:3, :3] = quaternion_matrix(node.get('rotation', (0, 0, 0, 1))) * np.asarray(node.get('scale', (1, 1, 1)), float)
    m[:3, 3] = node.get('translation', (0, 0, 0))
    return m


def slerp(a, b, t):
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    dot = a @ b
    b, dot = (-b, -dot) if dot < 0 else (b, dot)
    if dot > 1 - 1e-9:
        return a + t * (b - a)
    angle = np.arccos(dot)
    return (np.sin((1 - t) * angle) * a + np.sin(t * angle) * b) / np.sin(angle)


def wanted(name, only=(), hide=()):
    """Filter for a part called `Node/0`, with * and ?, capitals ignored. `Node/0` means that one part, `Node` every part of every
    node of that name (a name counts up to its first #). `hide` wins over `only`."""
    node = name.rpartition('/')[0]
    names = {name, node, node.partition('#')[0]}
    hit = lambda patterns: any(fnmatchcase(n.lower(), p.lower()) for n in names for p in patterns)
    return (not only or hit(only)) and not hit(hide)


class PosedGLB:
    def __init__(self, path):
        self.file = GLB(path)
        self.doc = self.file.doc
        self.nodes = self.doc.get('nodes', [])
        self.parent = {c: n for n, node in enumerate(self.nodes) for c in node.get('children', ())}
        self._cache = {}
        scenes, shown = self.doc.get('scenes'), list(range(len(self.nodes)))
        if scenes:  # a viewer opens one scene; nodes outside it are not shown
            shown, todo = [], list(scenes[self.doc.get('scene', 0)].get('nodes', ()))
            while todo:
                n = todo.pop()
                shown.append(n)
                todo += self.nodes[n].get('children', ())
        self.shown, self.label, used = sorted(shown), {}, set()
        given = {str(self.nodes[n].get('name', n)) for n in self.shown}
        for n in self.shown:
            name = str(self.nodes[n].get('name', n))
            self.label[n] = name
            if 'mesh' in self.nodes[n]:
                if name in used:
                    self.label[n] = f'{name}#{n}'
                    while self.label[n] in used | given:  # the file may already use such a name
                        self.label[n] += '#'
                used.add(self.label[n])

    def surfaces(self):
        """(node number, primitive number, part name, primitive) of every triangle surface shown. Points and lines are left out."""
        for n in self.shown:
            if 'mesh' in self.nodes[n]:
                for k, p in enumerate(self.doc['meshes'][self.nodes[n]['mesh']]['primitives']):
                    if p.get('mode', 4) >= 4:
                        yield n, k, f'{self.label[n]}/{k}', p

    def triangles(self, name, primitive):
        if primitive.get('mode', 4) > 4:
            raise ValueError(f'{name} is a triangle strip or fan; export plain triangles')
        if 'KHR_draco_mesh_compression' in primitive.get('extensions', {}):
            raise ValueError(f'{name} is compressed; export it without Draco')
        if 'indices' in primitive:
            return self.array(primitive['indices']).astype(int).reshape(-1, 3)
        return np.arange(self.doc['accessors'][primitive['attributes']['POSITION']]['count']).reshape(-1, 3)

    # --- data -----------------------------------------------------------------

    def _raw(self, view, offset, count, kind, wide):
        b, t = self.doc['bufferViews'][view], np.dtype(kind)
        if b.get('buffer', 0) != 0:
            raise ValueError('only the buffer inside the GLB is read')
        step = b.get('byteStride', t.itemsize * wide)
        if count and offset + (count - 1) * step + t.itemsize * wide > b['byteLength']:
            raise ValueError('an accessor runs past its buffer view')
        return np.ndarray((count, wide), t, self.file.bin, b.get('byteOffset', 0) + offset, (step, t.itemsize)).copy()

    def array(self, i):
        """Accessor as a table. Whole numbers stay whole unless the file calls them normalized."""
        if i in self._cache:
            return self._cache[i]
        a = self.doc['accessors'][i]
        kind, wide = KIND[a['componentType']], WIDTH[a['type']]
        out = self._raw(a['bufferView'], a.get('byteOffset', 0), a['count'], kind, wide) if 'bufferView' in a else np.zeros((a['count'], wide), kind)
        if 'sparse' in a:
            s = a['sparse']
            at = self._raw(s['indices']['bufferView'], s['indices'].get('byteOffset', 0), s['count'], KIND[s['indices']['componentType']], 1)[:, 0]
            out[at] = self._raw(s['values']['bufferView'], s['values'].get('byteOffset', 0), s['count'], kind, wide)
        if a.get('normalized'):
            out = np.maximum(out / float(np.iinfo(np.dtype(kind)).max), -1)
        self._cache[i] = out.astype(float) if a['componentType'] == 5126 or a.get('normalized') else out
        return self._cache[i]

    def morph_names(self, node):
        """Names of the morph targets of a mesh node; unnamed ones are called target 0, target 1, ..."""
        mesh = self.doc['meshes'][self.nodes[node]['mesh']]
        n = max(len(p.get('targets', ())) for p in mesh['primitives'])
        names = mesh.get('extras', {}).get('targetNames') or []
        return [names[k] if k < len(names) else f'target {k}' for k in range(n)]

    # --- pose -----------------------------------------------------------------

    def clip(self, name):
        found = [a for a in self.doc.get('animations', ()) if a.get('name') == name]
        if len(found) != 1:
            raise ValueError(f'expected one clip called {name!r}; the file has {[a.get("name") for a in self.doc.get("animations", ())]}')
        return found[0]

    def clip_length(self, name):
        return max(float(self.array(s['input']).max()) for s in self.clip(name)['samplers'])

    def clip_keys(self, name):
        """Every time at which some channel of the clip has a key."""
        return np.unique(np.concatenate([self.array(s['input'])[:, 0] for s in self.clip(name)['samplers']]))

    def _at_time(self, name, time):
        """{(node, path): value} of a clip at one time; LINEAR and STEP, as the glTF text defines them."""
        clip, out = self.clip(name), {}
        for channel in clip['channels']:
            s, target = clip['samplers'][channel['sampler']], channel['target']
            how, t = s.get('interpolation', 'LINEAR'), self.array(s['input'])[:, 0]
            if how not in ('LINEAR', 'STEP'):
                raise ValueError(f'{how} clips are not read')
            v = self.array(s['output']).astype(float).reshape(len(t), -1)
            i = int(np.clip(np.searchsorted(t, time, 'right') - 1, 0, len(t) - 1))
            j = min(i + 1, len(t) - 1)
            f = 0. if j == i or how == 'STEP' else float(np.clip((time - t[i]) / (t[j] - t[i]), 0, 1))
            out[target['node'], target['path']] = slerp(v[i], v[j], f) if target['path'] == 'rotation' else v[i] + f * (v[j] - v[i])
        return out

    def world(self, turn=None, moved=None):
        """World matrix of every node. `turn` maps a node name to a 3x3 rotation applied in that node's own frame."""
        turn, moved, out = turn or {}, moved or {}, {}
        for name in turn:
            if sum(n.get('name') == name for n in self.nodes) != 1:
                raise ValueError(f'expected one node called {name!r}')

        def local(n):
            node = self.nodes[n]
            m = node_matrix({**node, **{path: v for (k, path), v in moved.items() if k == n}} if moved else node)
            if node.get('name') in turn:
                m[:3, :3] = m[:3, :3] @ np.asarray(turn[node['name']], float)
            return m

        def place(n):
            if n not in out:
                out[n] = place(self.parent[n]) @ local(n) if n in self.parent else local(n)
            return out[n]
        for n in range(len(self.nodes)):
            place(n)
        return out

    def parts(self, only=(), hide=(), morphs=None, turn=None, clip=None, time=0.):
        """Triangle parts of the scene a viewer opens, in one world frame. Points and lines are not surfaces and are left out.

        `morphs` maps a morph name to its weight and reaches every mesh that has it; other targets keep the weight the
        file gives them. `clip` and `time` pose the file first; `turn` and `morphs` then go on top.
        """
        morphs, used = dict(morphs or {}), set()
        moved = self._at_time(clip, time) if clip else {}
        place, out = self.world(turn, moved), []
        weights = {}
        for n in self.shown:
            node = self.nodes[n]
            if 'mesh' in node:
                names = self.morph_names(n)
                weights[n] = np.zeros(len(names))
                rest = moved.get((n, 'weights'), node.get('weights', self.doc['meshes'][node['mesh']].get('weights', ())))
                weights[n][:len(rest)] = rest
                for k, name in enumerate(names):
                    if name in morphs:
                        weights[n][k] = morphs[name]
                        used.add(name)
        for n, _, name, p in self.surfaces():
            if not wanted(name, only, hide):
                continue
            node, at = self.nodes[n], p['attributes']
            v, tri = self.array(at['POSITION']).astype(float), self.triangles(name, p)
            for w, target in zip(weights[n], p.get('targets', ())):
                if w and 'POSITION' in target:
                    v = v + w * self.array(target['POSITION'])
            if 'skin' in node:
                v = self._skinned(node, at, v, place)
            else:
                v = v @ place[n][:3, :3].T + place[n][:3, 3]
                if np.linalg.det(place[n][:3, :3]) < 0:  # a mirrored node also turns its faces round
                    tri = tri[:, ::-1]
            material = self.doc['materials'][p['material']] if 'material' in p else {}
            out.append(Part(name, v, tri, bool(material.get('doubleSided'))))
        if set(morphs) - used:
            raise ValueError(f'no mesh has a morph called {sorted(set(morphs) - used)}')
        if not out:
            raise ValueError('no triangle part has the wanted name')
        return out

    def _skinned(self, node, at, v, place):
        skin = self.doc['skins'][node['skin']]
        move = np.array([place[j] for j in skin['joints']])
        if 'inverseBindMatrices' in skin:
            move = move @ self.array(skin['inverseBindMatrices']).reshape(-1, 4, 4).transpose(0, 2, 1)
        sets = range(sum(k.startswith('JOINTS_') for k in at))
        joints = np.hstack([self.array(at[f'JOINTS_{s}']) for s in sets]).astype(int)
        w = np.hstack([self.array(at[f'WEIGHTS_{s}']) for s in sets]).astype(float)
        if w.sum(1).min() <= 0:
            raise ValueError('a skinned vertex has no weight')
        m = np.einsum('vj,vjab->vab', w / w.sum(1, keepdims=True), move[joints])
        return np.einsum('vab,vb->va', m[:, :3, :3], v) + m[:, :3, 3]


def join(parts):
    """All parts as one triangle list, with the part number of every triangle."""
    start = np.cumsum([0] + [len(p.points) for p in parts])
    return (np.vstack([p.points for p in parts]), np.vstack([p.triangles + s for p, s in zip(parts, start)]),
            np.repeat(np.arange(len(parts)), [len(p.triangles) for p in parts]))
