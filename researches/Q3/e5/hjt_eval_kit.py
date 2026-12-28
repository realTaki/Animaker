"""Original binary FBX geometry loader, material-island subset selectors, orthographic rasterizer, and 3D surface metrics for Q3/e5.

External third-party FBX files are NOT distributed in this repository; pass local paths explicitly via CLI.
Mathematical operations, island ordering, z-cutoff (>= 1.36 m on Ningguang hair_main), area-weighted sampling (seed=42),
and symmetric KD-tree distance normalization are preserved identically from the original evaluation run.
"""
import os, struct, zlib
from collections import defaultdict, deque
import numpy as np
from scipy.spatial import cKDTree

def load_fbx_meshes(fbx_path):
    with open(fbx_path, "rb") as f:
        data = f.read()
    version = struct.unpack_from("<I", data, 23)[0]
    is_64 = version >= 7500

    def read_prop(buf, pos):
        tc = chr(buf[pos]); pos += 1
        if tc == 'Y': return struct.unpack_from("<h", buf, pos)[0], pos + 2
        if tc == 'C': return bool(buf[pos]), pos + 1
        if tc == 'I': return struct.unpack_from("<i", buf, pos)[0], pos + 4
        if tc == 'F': return struct.unpack_from("<f", buf, pos)[0], pos + 4
        if tc == 'D': return struct.unpack_from("<d", buf, pos)[0], pos + 8
        if tc == 'L': return struct.unpack_from("<q", buf, pos)[0], pos + 8
        if tc in ('f', 'd', 'l', 'i', 'b'):
            arr_len, enc, comp_len = struct.unpack_from("<III", buf, pos); pos += 12
            raw = buf[pos:pos + comp_len]; pos += comp_len
            if enc == 1: raw = zlib.decompress(raw)
            dt = {'f': np.float32, 'd': np.float64, 'l': np.int64, 'i': np.int32, 'b': np.uint8}[tc]
            return np.frombuffer(raw, dtype=dt), pos
        if tc in ('S', 'R'):
            slen = struct.unpack_from("<I", buf, pos)[0]; pos += 4
            val = buf[pos:pos + slen]; pos += slen
            return (val.decode("utf-8", errors="replace") if tc == 'S' else val), pos
        raise ValueError(tc)

    def read_node(buf, pos):
        if is_64:
            end_off, nprops, plen = struct.unpack_from("<QQQ", buf, pos); pos += 24
            nlen = 25
        else:
            end_off, nprops, plen = struct.unpack_from("<III", buf, pos); pos += 12
            nlen = 13
        namelen = buf[pos]; pos += 1
        if end_off == 0 and nprops == 0 and plen == 0 and namelen == 0:
            return None, pos
        name = buf[pos:pos + namelen].decode("utf-8", errors="replace"); pos += namelen
        props = []
        for _ in range(nprops):
            v, pos = read_prop(buf, pos); props.append(v)
        children = []
        while pos < end_off:
            if end_off - pos == nlen and buf[pos:end_off] == b'\x00' * nlen:
                pos = end_off; break
            ch, pos = read_node(buf, pos)
            if ch is None: pos = end_off; break
            children.append(ch)
        return (name, props, children), end_off

    nodes, pos = [], 27
    while pos < len(data):
        n, pos = read_node(data, pos)
        if n is None: break
        nodes.append(n)

    def fc(node, name):
        for ch in node[2]:
            if ch[0] == name: return ch
        return None

    objs = next(n for n in nodes if n[0] == "Objects")
    conns = next(n for n in nodes if n[0] == "Connections")
    geoms, models, mats = {}, {}, {}
    for obj in objs[2]:
        k, pr, _ = obj
        oid = pr[0] if pr else None
        cn = (pr[1] if len(pr) > 1 else "").split("\x00")[0]
        st = pr[2] if len(pr) > 2 else ""
        if k == "Geometry": geoms[oid] = (cn, st, obj)
        elif k == "Model": models[oid] = (cn, st, obj)
        elif k == "Material": mats[oid] = (cn, obj)

    c2p, p2c = defaultdict(list), defaultdict(list)
    for c in conns[2]:
        if c[0] == "C":
            c2p[c[1][1]].append(c[1][2]); p2c[c[1][2]].append(c[1][1])

    def p70(node):
        res = {}
        p = fc(node, "Properties70")
        if p:
            for item in p[2]:
                if item[0] == "P" and len(item[1]) >= 5:
                    res[item[1][0]] = item[1][4:]
        return res

    def euler_xyz(deg):
        rx, ry, rz = np.deg2rad(deg)
        cx, sx, cy, sy, cz, sz = np.cos(rx), np.sin(rx), np.cos(ry), np.sin(ry), np.cos(rz), np.sin(rz)
        Rx = np.array([[1,0,0],[0,cx,-sx],[0,sx,cx]])
        Ry = np.array([[cy,0,sy],[0,1,0],[-sy,0,cy]])
        Rz = np.array([[cz,-sz,0],[sz,cz,0],[0,0,1]])
        return Rz @ Ry @ Rx

    def world_mat(mid):
        cur, vis, chain = mid, set(), []
        while cur not in vis:
            vis.add(cur); chain.append(cur)
            ps = [pid for pid in c2p[cur] if pid in models and pid not in vis]
            if not ps: break
            cur = ps[0]
        M = np.eye(4)
        for nid in reversed(chain):
            pr = p70(models[nid][2])
            T = np.array(pr.get("Lcl Translation", [0,0,0])[:3], dtype=np.float64)
            R = np.array(pr.get("Lcl Rotation", [0,0,0])[:3], dtype=np.float64)
            PreR = np.array(pr.get("PreRotation", [0,0,0])[:3], dtype=np.float64)
            S = np.array(pr.get("Lcl Scaling", [1,1,1])[:3], dtype=np.float64)
            LM = np.eye(4)
            LM[:3,:3] = euler_xyz(PreR) @ euler_xyz(R) @ np.diag(S)
            LM[:3,3] = T
            M = M @ LM
        return M

    R_bl = np.array([[1,0,0],[0,0,-1],[0,1,0]], dtype=np.float64)
    out = {}
    for mid, (mname, mtype, _) in models.items():
        if mtype != "Mesh": continue
        gid = [c for c in p2c[mid] if c in geoms][0]
        mat_names = [mats[c][0] for c in p2c[mid] if c in mats]
        W = world_mat(mid)
        gnode = geoms[gid][2]
        verts = fc(gnode, "Vertices")[1][0].reshape(-1, 3)
        pvi = fc(gnode, "PolygonVertexIndex")[1][0]
        tris, cur = [], []
        for idx in pvi:
            if idx < 0:
                cur.append(~idx)
                for k in range(1, len(cur)-1): tris.append([cur[0], cur[k], cur[k+1]])
                cur = []
            else:
                cur.append(int(idx))
        tris = np.array(tris, dtype=np.int32)
        ln = fc(gnode, "LayerElementNormal")
        normals_raw = fc(ln, "Normals")[1][0].reshape(-1, 3)
        n_map = fc(ln, "MappingInformationType")[1][0]
        vh = np.hstack([verts, np.ones((len(verts), 1))])
        vw = (vh @ W.T)[:, :3] @ R_bl.T
        M3 = R_bl @ W[:3,:3]
        Nmat = np.linalg.inv(M3).T
        nw = normals_raw @ Nmat.T
        nw /= np.maximum(np.linalg.norm(nw, axis=1, keepdims=True), 1e-12)
        tri_normals = nw[tris] if n_map == "ByVertice" else nw.reshape(-1, 3, 3)
        lm = fc(gnode, "LayerElementMaterial")
        mt = fc(lm, "MappingInformationType")[1][0]
        marr = fc(lm, "Materials")[1][0]
        mat_per_tri = np.full(len(tris), int(marr[0]), dtype=np.int32) if mt == "AllSame" else marr.astype(np.int32)
        out[mname] = {"V": vw, "T": tris, "TN": tri_normals, "M": mat_per_tri, "mat_names": mat_names}
    return out

def slot_islands(mesh, slot_idx):
    vw, tris = mesh["V"], mesh["T"]
    idxs = np.nonzero(mesh["M"] == slot_idx)[0]
    st = tris[idxs]
    coord_to_g, v_to_g, adj = {}, {}, defaultdict(set)
    tri_g = []
    for tri in st:
        g3 = []
        for vi in tri:
            if vi not in v_to_g:
                k = (float(vw[vi,0]), float(vw[vi,1]), float(vw[vi,2]))
                if k not in coord_to_g: coord_to_g[k] = len(coord_to_g)
                v_to_g[vi] = coord_to_g[k]
            g3.append(v_to_g[vi])
        tri_g.append(g3)
        adj[g3[0]].update((g3[1], g3[2]))
        adj[g3[1]].update((g3[0], g3[2]))
        adj[g3[2]].update((g3[0], g3[1]))
    comp_of, comps = {}, []
    for g in range(len(coord_to_g)):
        if g in comp_of: continue
        q = deque([g]); comp_of[g] = len(comps); mem = []
        while q:
            u = q.popleft(); mem.append(u)
            for nb in adj[u]:
                if nb not in comp_of:
                    comp_of[nb] = len(comps); q.append(nb)
        comps.append(mem)
    ct = defaultdict(list)
    for ti, g3 in enumerate(tri_g): ct[comp_of[g3[0]]].append(idxs[ti])
    order = sorted(range(len(comps)), key=lambda ci: (-len(comps[ci]), ci))
    return [np.array(ct[ci], dtype=np.int32) for ci in order]

def load_lumine_subsets(fbx_path):
    m = load_fbx_meshes(fbx_path)
    hi = slot_islands(m["Body"], 0)
    bi = slot_islands(m["Body"], 1)
    parts = {
        "face": (m["Face"]["V"][m["Face"]["T"]], m["Face"]["TN"]),
        "face_eye": (m["Face_Eye"]["V"][m["Face_Eye"]["T"]], m["Face_Eye"]["TN"]),
        "brow": (m["Brow"]["V"][m["Brow"]["T"]], m["Brow"]["TN"]),
        "eyestar": (m["EyeStar"]["V"][m["EyeStar"]["T"]], m["EyeStar"]["TN"]),
        "iris_glints": (m["Body"]["V"][m["Body"]["T"][np.concatenate(hi[3:])]], m["Body"]["TN"][np.concatenate(hi[3:])]),
        "neck": (m["Body"]["V"][m["Body"]["T"][bi[8]]], m["Body"]["TN"][bi[8]]),
        "hair_cap": (m["Body"]["V"][m["Body"]["T"][hi[0]]], m["Body"]["TN"][hi[0]]),
        "side_lock_1": (m["Body"]["V"][m["Body"]["T"][hi[1]]], m["Body"]["TN"][hi[1]]),
        "side_lock_2": (m["Body"]["V"][m["Body"]["T"][hi[2]]], m["Body"]["TN"][hi[2]]),
    }
    hh_xyz = np.concatenate([v[0] for v in parts.values()], 0)
    hh_nrm = np.concatenate([v[1] for v in parts.values()], 0)
    fb_keys = ["face", "face_eye", "brow", "eyestar", "iris_glints", "neck"]
    fb_xyz = np.concatenate([parts[k][0] for k in fb_keys], 0)
    fb_nrm = np.concatenate([parts[k][1] for k in fb_keys], 0)
    pmin, pmax = hh_xyz.reshape(-1, 3).min(0), hh_xyz.reshape(-1, 3).max(0)
    target = 0.5 * (pmin + pmax)
    height = float(pmax[2] - pmin[2])
    scale640 = 640.0 * 0.83 / height
    return {"parts": parts, "head_hair": (hh_xyz, hh_nrm), "face_bare": (fb_xyz, fb_nrm),
            "target": target, "height": height, "scale640": scale640}

def load_ningguang_subsets(fbx_path):
    m = load_fbx_meshes(fbx_path)
    hi = slot_islands(m["Body"], 0)
    # Clip head_hair_upper: include Face, Face_Eye, Brow, iris_glints (hi[5,6,9,10]), hair_main (hi[0]), bun (hi[1]), ornaments (hi[2,3,4,7,8])
    parts = {
        "face": (m["Face"]["V"][m["Face"]["T"]], m["Face"]["TN"]),
        "face_eye": (m["Face_Eye"]["V"][m["Face_Eye"]["T"]], m["Face_Eye"]["TN"]),
        "brow": (m["Brow"]["V"][m["Brow"]["T"]], m["Brow"]["TN"]),
        "iris_glints": (m["Body"]["V"][m["Body"]["T"][np.concatenate([hi[5], hi[6], hi[9], hi[10]])]],
                        m["Body"]["TN"][np.concatenate([hi[5], hi[6], hi[9], hi[10]])]),
        "hair_main": (m["Body"]["V"][m["Body"]["T"][hi[0]]], m["Body"]["TN"][hi[0]]),
        "hair_bun": (m["Body"]["V"][m["Body"]["T"][hi[1]]], m["Body"]["TN"][hi[1]]),
        "hair_ornaments": (m["Body"]["V"][m["Body"]["T"][np.concatenate([hi[2], hi[3], hi[4], hi[7], hi[8]])]],
                           m["Body"]["TN"][np.concatenate([hi[2], hi[3], hi[4], hi[7], hi[8]])]),
    }
    hh_xyz = np.concatenate([v[0] for v in parts.values()], 0)
    hh_nrm = np.concatenate([v[1] for v in parts.values()], 0)
    # Also create upper-head subset (tris with centroid z >= 1.38) for head-scale comparison alongside full long hair
    cent_z = hh_xyz.mean(axis=1)[:, 2]
    upper_mask = cent_z >= 1.36
    uh_xyz, uh_nrm = hh_xyz[upper_mask], hh_nrm[upper_mask]
    pmin, pmax = uh_xyz.reshape(-1, 3).min(0), uh_xyz.reshape(-1, 3).max(0)
    target = 0.5 * (pmin + pmax)
    height = float(pmax[2] - pmin[2])
    scale640 = 640.0 * 0.80 / height
    return {"parts": parts, "head_hair_full": (hh_xyz, hh_nrm), "head_hair_upper": (uh_xyz, uh_nrm),
            "target": target, "height": height, "scale640": scale640}

def camera_basis(yaw_deg, elev_deg=0.0):
    a = np.deg2rad(yaw_deg); e = np.deg2rad(elev_deg)
    right = np.array([np.cos(a), np.sin(a), 0.0], dtype=np.float64)
    near = np.array([np.sin(a)*np.cos(e), -np.cos(a)*np.cos(e), np.sin(e)], dtype=np.float64)
    up = np.cross(near, right)
    return right, up, near, np.vstack([right, up, near])

def rasterize_ortho(tris_xyz, tris_nrm, target, scale, yaw_deg, elev_deg=0.0, size=256, backface_cull=True):
    right, up, near, R = camera_basis(yaw_deg, elev_deg)
    l_cam = np.array([-0.36, 0.75, 0.78], dtype=np.float64); l_cam /= np.linalg.norm(l_cam)
    l_world = R.T @ l_cam

    P = tris_xyz - target[None, None, :]
    X = size / 2.0 + scale * (P @ right)
    Y = size / 2.0 - scale * (P @ up)
    Z = P @ near

    area2 = (X[:,1]-X[:,0])*(Y[:,2]-Y[:,0]) - (Y[:,1]-Y[:,0])*(X[:,2]-X[:,0])
    if backface_cull:
        valid_tris = np.nonzero(area2 < -1e-9)[0]
    else:
        valid_tris = np.nonzero(np.abs(area2) > 1e-9)[0]

    ndotl = np.clip(np.einsum("tij,j->ti", tris_nrm, l_world), 0.0, 1.0)
    br = 0.48 + 0.52 * ndotl

    gray = np.zeros((size, size), dtype=np.float32)
    zbuf = np.full((size, size), -np.inf, dtype=np.float64)
    mask = np.zeros((size, size), dtype=bool)

    for ti in valid_tris:
        x0, x1, x2 = X[ti]; y0, y1, y2 = Y[ti]
        minx = max(0, int(np.floor(min(x0, x1, x2))))
        maxx = min(size - 1, int(np.ceil(max(x0, x1, x2))))
        miny = max(0, int(np.floor(min(y0, y1, y2))))
        maxy = min(size - 1, int(np.ceil(max(y0, y1, y2))))
        if minx > maxx or miny > maxy: continue
        xs = np.arange(minx, maxx + 1, dtype=np.float64) + 0.5
        ys = np.arange(miny, maxy + 1, dtype=np.float64) + 0.5
        px, py = np.meshgrid(xs, ys)
        denom = area2[ti]
        w0 = ((x1 - px)*(y2 - py) - (y1 - py)*(x2 - px)) / denom
        w1 = ((x2 - px)*(y0 - py) - (y2 - py)*(x0 - px)) / denom
        w2 = 1.0 - w0 - w1
        inside = (w0 >= -1e-9) & (w1 >= -1e-9) & (w2 >= -1e-9)
        if not np.any(inside): continue
        z = w0*Z[ti,0] + w1*Z[ti,1] + w2*Z[ti,2]
        sub_z = zbuf[miny:maxy+1, minx:maxx+1]
        upd = inside & (z > sub_z)
        if not np.any(upd): continue
        sub_z[upd] = z[upd]
        mask[miny:maxy+1, minx:maxx+1][upd] = True
        b = (w0*br[ti,0] + w1*br[ti,1] + w2*br[ti,2])[upd]
        gray[miny:maxy+1, minx:maxx+1][upd] = b

    return mask, gray, zbuf

def sample_surface_points(tris_xyz, n_samples=10000, seed=42):
    rng = np.random.default_rng(seed)
    v0, v1, v2 = tris_xyz[:, 0], tris_xyz[:, 1], tris_xyz[:, 2]
    areas = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
    probs = areas / np.maximum(areas.sum(), 1e-12)
    idx = rng.choice(len(tris_xyz), size=n_samples, p=probs)
    r1 = np.sqrt(rng.random(n_samples))[:, None]
    r2 = rng.random(n_samples)[:, None]
    pts = (1 - r1) * v0[idx] + r1 * (1 - r2) * v1[idx] + r1 * r2 * v2[idx]
    return pts

def symmetric_surface_metrics(pts_a, pts_b, height_scale):
    ta = cKDTree(pts_a)
    tb = cKDTree(pts_b)
    da, _ = tb.query(pts_a)
    db, _ = ta.query(pts_b)
    all_d = np.concatenate([da, db])
    rms = float(np.sqrt(np.mean(all_d ** 2)) / height_scale)
    p95 = float(np.percentile(all_d, 95) / height_scale)
    mean_d = float(np.mean(all_d) / height_scale)
    a2b_rms = float(np.sqrt(np.mean(da ** 2)) / height_scale)
    b2a_rms = float(np.sqrt(np.mean(db ** 2)) / height_scale)
    return {"sym_rms_over_H": rms, "sym_mean_over_H": mean_d, "sym_p95_over_H": p95,
            "a2b_rms_over_H": a2b_rms, "b2a_rms_over_H": b2a_rms}
