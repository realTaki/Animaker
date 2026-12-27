#!/usr/bin/env python3
"""
Compositional Layered Editable Hair Solver (v2) — Pure CPU, Mask-Only, <= 1,680 T.
Three matched-budget arms:
  1. arm1_radial_closed : Single-valued radial cranial cap (Q3/e2 baseline class, 14 controls)
  2. arm2_arched_shell  : Open-front arched cranial shell + smooth lower nape inner-skirt lining (18 controls)
  3. arm3_compositional : Open-front arched cranial shell + nape inner lining + K residual-driven
                          editable 3D tapered bangs/cheek hair locks (<= 1,680 T total)
"""
import math
import time
import numpy as np
from scipy.ndimage import binary_fill_holes, label as nd_label


def camera_basis(yaw_deg, elev_deg):
    yr = math.radians(yaw_deg)
    er = math.radians(elev_deg)
    # Matches Blender/hjt_eval_kit basis exactly
    view_from = np.array([
        math.sin(yr) * math.cos(er),
        -math.cos(yr) * math.cos(er),
        math.sin(er),
    ], dtype=np.float64)
    view_dir = -view_from  # camera looks toward origin
    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    right = np.cross(view_dir, world_up)
    rn = np.linalg.norm(right)
    right = right / rn if rn > 1e-12 else np.array([1.0, 0.0, 0.0])
    up = np.cross(right, view_dir)
    up = up / np.linalg.norm(up)
    return right, up, view_from


def rasterize_mask_fast(tris_xyz, target, scale, yaw_deg, elev_deg=0.0, size=128, backface_cull=True, return_depth=False):
    """Exact single-sided orthographic rasterizer matching Blender/hjt_eval_kit pixel-for-pixel."""
    right, up, view_from = camera_basis(yaw_deg, elev_deg)
    rel = tris_xyz - target[None, None, :]
    u = rel @ right
    v = rel @ up
    d = -(rel @ view_from)  # smaller d = closer to camera (view_from is toward camera)

    # Geometric normal for backface culling
    e1 = tris_xyz[:, 1] - tris_xyz[:, 0]
    e2 = tris_xyz[:, 2] - tris_xyz[:, 0]
    nrm = np.cross(e1, e2)
    if backface_cull:
        front = (nrm @ view_from) > 0.0
        if not np.any(front):
            empty = np.zeros((size, size), dtype=bool)
            if return_depth:
                return empty, np.full((size, size), np.inf, dtype=np.float64)
            return empty
        u = u[front]
        v = v[front]
        d = d[front]

    sx = size * 0.5 + scale * u
    sy = size * 0.5 - scale * v

    mask = np.zeros((size, size), dtype=bool)
    zbuf = np.full((size, size), np.inf, dtype=np.float64) if return_depth else None

    x0, x1, x2 = sx[:, 0], sx[:, 1], sx[:, 2]
    y0, y1, y2 = sy[:, 0], sy[:, 1], sy[:, 2]
    d0, d1, d2 = d[:, 0], d[:, 1], d[:, 2]

    area = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)
    valid = np.abs(area) > 1e-9

    min_x = np.maximum(0, np.floor(np.minimum(np.minimum(x0, x1), x2)).astype(np.int32))
    max_x = np.minimum(size - 1, np.ceil(np.maximum(np.maximum(x0, x1), x2)).astype(np.int32))
    min_y = np.maximum(0, np.floor(np.minimum(np.minimum(y0, y1), y2)).astype(np.int32))
    max_y = np.minimum(size - 1, np.ceil(np.maximum(np.maximum(y0, y1), y2)).astype(np.int32))
    valid &= (min_x <= max_x) & (min_y <= max_y)
    idxs = np.nonzero(valid)[0]

    for i in idxs:
        ax0, ax1, ax2 = x0[i], x1[i], x2[i]
        ay0, ay1, ay2 = y0[i], y1[i], y2[i]
        inv_a = 1.0 / area[i]
        xs = np.arange(min_x[i], max_x[i] + 1, dtype=np.float64) + 0.5
        ys = np.arange(min_y[i], max_y[i] + 1, dtype=np.float64) + 0.5
        gx = xs[None, :]
        gy = ys[:, None]
        w0 = ((ax1 - gx) * (ay2 - gy) - (ay1 - gy) * (ax2 - gx)) * inv_a
        w1 = ((ax2 - gx) * (ay0 - gy) - (ay2 - gy) * (ax0 - gx)) * inv_a
        w2 = 1.0 - w0 - w1
        hit = (w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6)
        if not np.any(hit):
            continue
        ys_sl = slice(min_y[i], max_y[i] + 1)
        xs_sl = slice(min_x[i], max_x[i] + 1)
        if return_depth:
            zp = w0 * d0[i] + w1 * d1[i] + w2 * d2[i]
            sub_z = zbuf[ys_sl, xs_sl]
            upd = hit & (zp < sub_z)
            if np.any(upd):
                sub_z[upd] = zp[upd]
                mask[ys_sl, xs_sl][upd] = True
        else:
            mask[ys_sl, xs_sl] |= hit

    if return_depth:
        return mask, zbuf
    return mask


def extract_significant_holes(mask, min_area=15, min_frac=0.05):
    """Return boolean mask of significant interior holes, filtering tiny hem-tip noise pixels."""
    raw = binary_fill_holes(mask) & (~mask)
    total = int(np.count_nonzero(raw))
    if total < min_area:
        return np.zeros_like(mask, dtype=bool)
    lbl, n_cc = nd_label(raw)
    out = np.zeros_like(mask, dtype=bool)
    thresh = max(min_area, int(total * min_frac))
    for c in range(1, n_cc + 1):
        comp = (lbl == c)
        if int(np.count_nonzero(comp)) >= thresh:
            out |= comp
    return out


def infer_mask_only_envelope(fit_masks, fit_yaws, target, scale, size=128):
    """
    Strictly from the 6 level masks + camera poses (ZERO 3D source geometry!), infer:
      - 3D bounding center & vertical span [z_bot, z_top], H_est
      - Filled-mask 3D visual hull outer radius table R_hull(z, phi) & per-azimuth hem z_hull_hem(phi)
      - Main interior face-window hole bounds (z_hole_bot, z_hole_top, phi_arch_center, phi_arch_hw)
    """
    ys_all = []
    for m in fit_masks:
        ys, _ = np.nonzero(m)
        if len(ys) > 0:
            ys_all.append((int(ys.min()), int(ys.max())))
    y_top_px = min(a for a, _ in ys_all)
    y_bot_px = max(b for _, b in ys_all)
    z_top = float(target[2] + (size * 0.5 - (y_top_px + 0.5)) / scale)
    z_bot = float(target[2] + (size * 0.5 - (y_bot_px + 0.5)) / scale)
    H_est = max(1e-4, z_top - z_bot)

    x_ests, y_ests = [], []
    for m, ydeg in zip(fit_masks, fit_yaws):
        _, xs = np.nonzero(binary_fill_holes(m))
        if len(xs) == 0:
            continue
        u_mid = (0.5 * (xs.min() + xs.max()) + 0.5 - size * 0.5) / scale
        ym = ydeg % 360.0
        if ym < 1.0 or ym > 359.0:
            x_ests.append(target[0] + u_mid)
        elif abs(ym - 180.0) < 1.0:
            x_ests.append(target[0] - u_mid)
        elif abs(ym - 90.0) < 1.0:
            y_ests.append(target[1] + u_mid)
        elif abs(ym - 270.0) < 1.0:
            y_ests.append(target[1] - u_mid)
    cx = float(np.mean(x_ests)) if x_ests else float(target[0])
    cy = float(np.mean(y_ests)) if y_ests else float(target[1])
    cz = 0.5 * (z_bot + z_top)

    # Filled-mask visual hull on dense cylindrical grid (front face hole never tunnels through back hair)
    filled_masks = [binary_fill_holes(m) for m in fit_masks]
    Nz_grid, Nphi_grid, Nr_grid = 36, 48, 48
    z_lin = np.linspace(z_bot + 0.01 * H_est, z_top - 0.01 * H_est, Nz_grid)
    phi_lin = np.linspace(-math.pi, math.pi, Nphi_grid, endpoint=False)
    r_max_box = 0.78 * H_est
    r_lin = np.linspace(0.0, r_max_box, Nr_grid)

    Z3, P3, R3 = np.meshgrid(z_lin, phi_lin, r_lin, indexing='ij')
    X3 = cx + R3 * np.sin(P3)
    Y3 = cy - R3 * np.cos(P3)

    occ = np.ones((Nz_grid, Nphi_grid, Nr_grid), dtype=bool)
    for fm, ydeg in zip(filled_masks, fit_yaws):
        right, up, _ = camera_basis(ydeg, 0.0)
        u = (X3 - target[0]) * right[0] + (Y3 - target[1]) * right[1]
        v = (Z3 - target[2]) * up[2]
        px = np.floor(size * 0.5 + scale * u).astype(np.int32)
        py = np.floor(size * 0.5 - scale * v).astype(np.int32)
        inb = (px >= 0) & (px < size) & (py >= 0) & (py < size)
        occ &= (fm[np.clip(py, 0, size - 1), np.clip(px, 0, size - 1)] & inb)

    r_outer = np.zeros((Nz_grid, Nphi_grid), dtype=np.float64)
    has_occ = occ.any(axis=2)
    for iz in range(Nz_grid):
        for ip in range(Nphi_grid):
            if has_occ[iz, ip]:
                r_outer[iz, ip] = r_lin[np.nonzero(occ[iz, ip])[0][-1]]

    # Fill any empty crown/hem slots smoothly along z so locks never collapse inward
    r_outer_filled = r_outer.copy()
    for ip in range(Nphi_grid):
        nz = np.nonzero(r_outer[:, ip] > 0.04 * H_est)[0]
        if len(nz) > 0:
            first, last = nz[0], nz[-1]
            r_outer_filled[:first, ip] = r_outer[first, ip]
            r_outer_filled[last + 1:, ip] = r_outer[last, ip] * np.linspace(0.85, 0.25, Nz_grid - 1 - last)

    z_hull_hem = np.full(Nphi_grid, z_bot, dtype=np.float64)
    for ip in range(Nphi_grid):
        nz = np.nonzero(r_outer[:, ip] > 0.04 * H_est)[0]
        if len(nz) > 0:
            z_hull_hem[ip] = z_lin[nz[0]]

    # Extract MAIN front interior hole geometry (filtering tiny hem-tip noise pixels!)
    m0 = None
    for m, ydeg in zip(fit_masks, fit_yaws):
        if abs(ydeg % 360.0) < 1.0 or abs((ydeg % 360.0) - 360.0) < 1.0:
            m0 = m
            break
    holes0 = extract_significant_holes(m0, min_area=max(12, int(size * size * 0.0008)), min_frac=0.04) if m0 is not None else np.zeros((size, size), dtype=bool)
    hy, hx = np.nonzero(holes0)
    if len(hy) > 15:
        z_hole_top = float(target[2] + (size * 0.5 - (float(hy.min()) + 0.5)) / scale)
        z_hole_bot = float(target[2] + (size * 0.5 - (float(hy.max()) + 0.5)) / scale)
        x_hole_min = float(target[0] + (float(hx.min()) + 0.5 - size * 0.5) / scale)
        x_hole_max = float(target[0] + (float(hx.max()) + 0.5 - size * 0.5) / scale)
        x_hole_mid = 0.5 * (x_hole_min + x_hole_max)
        half_w_hole = 0.5 * (x_hole_max - x_hole_min)
        mid_iz = int(np.argmin(np.abs(z_lin - 0.5 * (z_hole_bot + z_hole_top))))
        front_ip = Nphi_grid // 2
        r_front = max(0.25 * H_est, float(r_outer_filled[mid_iz, front_ip]))
        phi_arch_center = math.asin(np.clip((x_hole_mid - cx) / max(r_front, 1e-4), -0.5, 0.5))
        phi_arch = math.asin(min(0.94, (half_w_hole * 1.12) / max(r_front, 1e-4)))
        has_front_hole = True
    else:
        z_hole_top = cz + 0.12 * H_est
        z_hole_bot = cz - 0.12 * H_est
        phi_arch_center = 0.0
        phi_arch = 0.65
        has_front_hole = False

    return {
        "center": np.array([cx, cy, cz], dtype=np.float64),
        "z_bot": z_bot, "z_top": z_top, "H_est": H_est,
        "z_lin": z_lin, "phi_lin": phi_lin,
        "r_outer": r_outer, "r_outer_filled": r_outer_filled,
        "z_hull_hem": z_hull_hem,
        "z_hole_top": z_hole_top, "z_hole_bot": z_hole_bot,
        "phi_arch_center": phi_arch_center, "phi_arch": phi_arch,
        "has_front_hole": has_front_hole,
        "holes0_main": holes0,
    }


def _smooth_interp_r(r_table, z_lin, phi_lin, z_val, phi_val):
    Nz, Np = r_table.shape
    fz = np.clip((z_val - z_lin[0]) / max(1e-6, z_lin[-1] - z_lin[0]) * (Nz - 1), 0.0, Nz - 1.0001)
    iz0 = np.floor(fz).astype(np.int32)
    tz = fz - iz0
    p_wrap = ((phi_val + math.pi) % (2.0 * math.pi)) / (2.0 * math.pi) * Np
    ip0 = np.floor(p_wrap).astype(np.int32) % Np
    ip1 = (ip0 + 1) % Np
    tp = p_wrap - np.floor(p_wrap)
    v00 = r_table[iz0, ip0]
    v01 = r_table[iz0, ip1]
    v10 = r_table[iz0 + 1, ip0]
    v11 = r_table[iz0 + 1, ip1]
    return (1.0 - tz) * ((1.0 - tp) * v00 + tp * v01) + tz * ((1.0 - tp) * v10 + tp * v11)


def _ang_diff(a, b):
    return (a - b + math.pi) % (2.0 * math.pi) - math.pi


def build_radial_shell_mesh(env, params, open_front_arch=False, include_nape_lining=False, n_rings=16, n_az=36):
    """
    Build Layer 1A (outward-facing cranial shell) + optional Layer 1B (smooth inward-facing lower nape inner lining).
    Returns (shell_tris_xyz, nape_tris_xyz, info).
    """
    cx, cy, cz = env["center"]
    z_bot, z_top, H = env["z_bot"], env["z_top"], env["H_est"]
    z_lin, phi_lin = env["z_lin"], env["phi_lin"]
    r_outer = env["r_outer"]

    c0, c1, s1, c2, c3, c_low = params[0:6]
    h0, h1, h2, h3, h4, h5 = params[6:12]
    dz_top = params[12] * H
    flare = params[13]

    phis = np.linspace(-math.pi, math.pi, n_az, endpoint=False)
    base_hem = np.interp(phis, phi_lin, env["z_hull_hem"])
    base_hem = np.convolve(np.pad(base_hem, 1, mode='wrap'), np.array([0.2, 0.6, 0.2]), mode='valid')

    hem_z_full = base_hem + H * (
        h0 + h1 * np.cos(phis) + h2 * np.sin(phis) + h3 * np.cos(2 * phis) + h4 * np.cos(3 * phis) + h5 * np.cos(4 * phis)
    )
    hem_z = hem_z_full.copy()

    arch_hw = env["phi_arch"]
    arch_center = env["phi_arch_center"]
    if open_front_arch and env["has_front_hole"]:
        arch_hw = float(np.clip(env["phi_arch"] + params[14], 0.30, 1.55))
        arch_h = env["z_hole_top"] + params[15] * H
        arch_sharp = float(np.clip(2.2 + params[16], 1.0, 6.0))
        dphi = np.abs(_ang_diff(phis, arch_center))
        u_arch = dphi / arch_hw
        w_arch = np.where(u_arch < 1.0, np.cos(0.5 * math.pi * (u_arch ** (arch_sharp * 0.5))) ** 2, 0.0)
        hem_z = np.maximum(hem_z, hem_z * (1.0 - w_arch) + arch_h * w_arch)

    z_apex = z_top + dz_top
    hem_z = np.clip(hem_z, z_bot - 0.06 * H, z_apex - 0.05 * H)
    hem_z_full = np.clip(hem_z_full, z_bot - 0.06 * H, z_apex - 0.05 * H)

    vs = np.linspace(0.0, 1.0, n_rings + 1)[1:]
    vs_pow = np.sin(0.5 * math.pi * vs) ** 1.15

    verts = [np.array([cx, cy, z_apex], dtype=np.float64)]
    for ir, v in enumerate(vs_pow):
        z_ring = z_apex * (1.0 - v) + hem_z * v
        r_base = _smooth_interp_r(r_outer, z_lin, phi_lin, z_ring, phis)
        r_dome_min = 0.025 * H * math.sqrt(max(0.0, 1.0 - (1.0 - v) ** 2))
        r_base = np.maximum(r_base, r_dome_min)
        mult = (1.0 + c0 + c1 * np.cos(phis) + s1 * np.sin(phis) + c2 * np.cos(2 * phis)
                + c3 * np.cos(3 * phis) + c_low * (v - 0.5) + flare * (v ** 3))
        r_ring = np.maximum(0.004 * H, r_base * np.clip(mult, 0.35, 1.65))
        if ir == 0:
            r_ring = np.minimum(r_ring, 0.22 * H)
        xs = cx + r_ring * np.sin(phis)
        ys = cy - r_ring * np.cos(phis)
        for j in range(n_az):
            verts.append(np.array([xs[j], ys[j], z_ring[j]], dtype=np.float64))

    verts = np.array(verts, dtype=np.float64)
    tris = []
    for j in range(n_az):
        jn = (j + 1) % n_az
        tris.append((0, 1 + j, 1 + jn))
    for ir in range(n_rings - 1):
        row0 = 1 + ir * n_az
        row1 = 1 + (ir + 1) * n_az
        for j in range(n_az):
            jn = (j + 1) % n_az
            a, b = row0 + j, row0 + jn
            c, d = row1 + j, row1 + jn
            tris.append((a, c, d))
            tris.append((a, d, b))
    shell_tris_xyz = verts[np.array(tris, dtype=np.int32)]

    # Layer 1B: Smooth Lower Nape Inner-Skirt Lining (inward-facing, crisp top rim at z_nape_cut!)
    nape_tris_xyz = np.zeros((0, 3, 3), dtype=np.float64)
    if include_nape_lining and open_front_arch and env["has_front_hole"]:
        z_nape_cut = float(np.clip(env["z_hole_bot"] + params[17] * H, z_bot + 0.02 * H, z_apex - 0.10 * H))
        # Cover rear/side azimuths outside front opening |phi - arch_center| >= phi_start
        phi_start = max(0.55, arch_hw * 0.72)
        # Order rear azimuths continuously from +phi_start -> +pi -> -pi -> -phi_start (20 steps)
        n_nape_az = 20
        n_nape_rings = 4
        span_ang = 2.0 * math.pi - 2.0 * phi_start
        # Angular parameter going from arch_center + phi_start around back to arch_center + 2*pi - phi_start
        nape_phis = arch_center + phi_start + np.linspace(0.0, span_ang, n_nape_az)
        nape_phis_w = (nape_phis + math.pi) % (2.0 * math.pi) - math.pi
        # Interpolate outer hem_z at nape_phis_w
        nape_hem = np.interp(nape_phis_w, phis, hem_z_full, period=2.0 * math.pi)
        # Only drop below z_nape_cut
        nape_bot = np.minimum(nape_hem, z_nape_cut - 0.005 * H)
        nape_verts = []
        for ir in range(n_nape_rings + 1):
            t = ir / n_nape_rings
            z_r = z_nape_cut * (1.0 - t) + nape_bot * t
            v_approx = np.clip((z_apex - z_r) / np.maximum(1e-4, z_apex - nape_bot), 0.0, 1.0)
            r_base = _smooth_interp_r(env["r_outer_filled"], z_lin, phi_lin, z_r, nape_phis_w)
            mult = (1.0 + c0 + c1 * np.cos(nape_phis_w) + s1 * np.sin(nape_phis_w)
                    + c2 * np.cos(2 * nape_phis_w) + c3 * np.cos(3 * nape_phis_w)
                    + c_low * (v_approx - 0.5) + flare * (v_approx ** 3))
            # Slightly inset (-4%) so it forms a clean non-intersecting inner lining
            r_in = np.maximum(0.01 * H, 0.96 * r_base * np.clip(mult, 0.35, 1.65))
            xs = cx + r_in * np.sin(nape_phis_w)
            ys = cy - r_in * np.cos(nape_phis_w)
            for j in range(n_nape_az):
                nape_verts.append(np.array([xs[j], ys[j], z_r[j]], dtype=np.float64))
        nape_verts = np.array(nape_verts, dtype=np.float64)
        ntris = []
        for ir in range(n_nape_rings):
            r0 = ir * n_nape_az
            r1 = (ir + 1) * n_nape_az
            for j in range(n_nape_az - 1):
                a, b = r0 + j, r0 + j + 1
                c, d = r1 + j, r1 + j + 1
                # Reversed winding => INWARD-facing normal (visible looking through face window!)
                ntris.append((a, d, c))
                ntris.append((a, b, d))
        nape_tris_xyz = nape_verts[np.array(ntris, dtype=np.int32)]

    return shell_tris_xyz, nape_tris_xyz, {
        "shell_tris": int(len(shell_tris_xyz)),
        "nape_tris": int(len(nape_tris_xyz)),
    }


def build_editable_lock_ribbon(env, lock_p, n_seg=6, n_prof=4):
    """
    Build one editable, tapered, cambered 3D anime hair lock (44 triangles at n_seg=6, n_prof=4).
    7 artist parameters in lock_p:
      [0] phi_root   : root azimuth on cranial shell (rad)
      [1] z_root_rel : root height fraction in [0, 1] of [z_bot, z_top]
      [2] length_rel : vertical drop length fraction of H_est
      [3] dphi_tip   : lateral sweep/curl from root to tip (rad)
      [4] dr_mid     : radial outward bow at mid-lock (fraction of H_est)
      [5] w_root     : angular half-width at root (rad)
      [6] dr_tip     : radial flare at tip (fraction of H_est)
    """
    cx, cy, cz = env["center"]
    z_bot, z_top, H = env["z_bot"], env["z_top"], env["H_est"]
    z_lin, phi_lin = env["z_lin"], env["phi_lin"]
    r_tab = env["r_outer_filled"]

    phi_root, z_root_rel, length_rel, dphi_tip, dr_mid, w_root, dr_tip = lock_p
    z_root = z_bot + float(np.clip(z_root_rel, 0.12, 0.97)) * H
    z_tip = float(np.clip(z_root - float(np.clip(length_rel, 0.04, 0.75)) * H, z_bot - 0.04 * H, z_root - 0.025 * H))
    w_root = float(np.clip(w_root, 0.035, 0.45))

    ss = np.linspace(0.0, 1.0, n_seg + 1)
    prof_u = np.array([0.0, 1.0, 0.0, -1.0])
    prof_n = np.array([1.0, -0.05, -0.40, -0.05])

    # Anchor base radius at crown/root smoothly so lock never collapses inward across empty face cavity
    r_root_base = float(_smooth_interp_r(r_tab, z_lin, phi_lin, np.array([z_root]), np.array([phi_root]))[0])
    r_root_base = max(0.28 * H, r_root_base)

    ring_verts = []
    for s in ss[:-1]:
        z_s = z_root * (1.0 - s) + z_tip * s
        phi_s = phi_root + dphi_tip * (s ** 1.30)
        r_loc = float(_smooth_interp_r(r_tab, z_lin, phi_lin, np.array([z_s]), np.array([phi_s]))[0])
        r_base = max(r_loc, 0.88 * r_root_base)
        r_s = r_base + (4.0 * s * (1.0 - s) * dr_mid + (s ** 2) * dr_tip) * H
        taper = (1.0 - (s ** 1.55)) ** 0.80
        half_w = max(0.003 * H, w_root * r_s * taper)
        thick = max(0.004 * H, 0.028 * H * taper)
        radial = np.array([math.sin(phi_s), -math.cos(phi_s), 0.0])
        tangent = np.array([math.cos(phi_s), math.sin(phi_s), 0.0])
        center = np.array([cx + r_s * radial[0], cy + r_s * radial[1], z_s])
        ring_verts.append([center + prof_u[k] * half_w * tangent + prof_n[k] * thick * radial for k in range(n_prof)])

    phi_t = phi_root + dphi_tip
    r_loc_t = float(_smooth_interp_r(r_tab, z_lin, phi_lin, np.array([z_tip]), np.array([phi_t]))[0])
    r_t = max(r_loc_t, 0.84 * r_root_base) + dr_tip * H
    tip_v = np.array([cx + r_t * math.sin(phi_t), cy - r_t * math.cos(phi_t), z_tip], dtype=np.float64)

    verts = np.array([p for ring in ring_verts for p in ring] + [tip_v], dtype=np.float64)
    tip_idx = len(verts) - 1
    tris = []
    for ir in range(n_seg - 1):
        r0 = ir * n_prof
        r1 = (ir + 1) * n_prof
        for k in range(n_prof):
            kn = (k + 1) % n_prof
            a, b = r0 + k, r0 + kn
            c, d = r1 + k, r1 + kn
            tris.append((a, c, d))
            tris.append((a, d, b))
    rlast = (n_seg - 1) * n_prof
    for k in range(n_prof):
        kn = (k + 1) % n_prof
        tris.append((rlast + k, tip_idx, rlast + kn))
    return verts[np.array(tris, dtype=np.int32)]


def score_masks(pred_masks, fit_masks, fit_holes, hole_weight=0.40):
    ious = []
    hfills = []
    for m_gt, h_gt, m_pr in zip(fit_masks, fit_holes, pred_masks):
        inter = np.count_nonzero(m_gt & m_pr)
        union = np.count_nonzero(m_gt | m_pr)
        ious.append(inter / union if union > 0 else 0.0)
        hc = np.count_nonzero(h_gt)
        if hc >= 15:
            hfills.append(np.count_nonzero(h_gt & m_pr) / hc)
    mean_iou = float(np.mean(ious))
    mean_hf = float(np.mean(hfills)) if hfills else 0.0
    loss = (1.0 - mean_iou) + hole_weight * mean_hf
    return loss, mean_iou, mean_hf


def propose_lock_from_residual(env, curr_masks, fit_masks, fit_yaws, target, scale, size=128):
    """
    Propose top 1-3 candidate 3D hair locks strictly from uncovered residual foreground pixels
    across front (0 deg) and oblique (+-45 deg) views. ZERO 3D source geometry!
    """
    cx, cy, cz = env["center"]
    z_bot, z_top, H = env["z_bot"], env["z_top"], env["H_est"]
    mid_iz = env["r_outer_filled"].shape[0] // 2
    r_front = max(0.30 * H, float(np.median(env["r_outer_filled"][mid_iz, :])))

    proposals = []
    # Check ALL fit views (0, +-45, +-90, 180) for significant uncovered residual foreground blobs
    for v_idx, ydeg in enumerate(fit_yaws):
        ym = ((ydeg + 180.0) % 360.0) - 180.0
        resid = fit_masks[v_idx] & (~curr_masks[v_idx])
        lbl, n_cc = nd_label(resid)
        if n_cc == 0:
            continue
        # Rank connected components by pixel area
        comps = []
        for c in range(1, n_cc + 1):
            cm = (lbl == c)
            area = int(np.count_nonzero(cm))
            if area >= 12:
                comps.append((area, cm))
        comps.sort(key=lambda t: t[0], reverse=True)
        for area, cm in comps[:2]:
            ys, xs = np.nonzero(cm)
            y_top_b = float(np.percentile(ys, 8))
            y_bot_b = float(np.percentile(ys, 94))
            x_top_b = float(np.median(xs[ys <= np.percentile(ys, 25)])) if len(xs) >= 4 else float(np.mean(xs))
            x_bot_b = float(np.median(xs[ys >= np.percentile(ys, 75)])) if len(xs) >= 4 else float(np.mean(xs))
            x_span_px = float(np.percentile(xs, 90) - np.percentile(xs, 10))

            u_top = (x_top_b + 0.5 - size * 0.5) / scale
            u_bot = (x_bot_b + 0.5 - size * 0.5) / scale
            z_r = float(target[2] + (size * 0.5 - (y_top_b + 0.5)) / scale) + 0.05 * H
            z_t = float(target[2] + (size * 0.5 - (y_bot_b + 0.5)) / scale)

            # Back-project horizontal screen offset u onto front-facing cylinder of yaw view ym
            # At yaw=ym, u = r * sin(phi - ym) => phi = ym + asin(u / r)
            yr = math.radians(ym)
            # Project center shift for this view
            right, _, _ = camera_basis(ym, 0.0)
            u_center = float((cx - target[0]) * right[0] + (cy - target[1]) * right[1])
            phi_r = yr + math.asin(np.clip((u_top - u_center) / max(r_front, 1e-4), -0.90, 0.90))
            phi_t = yr + math.asin(np.clip((u_bot - u_center) / max(r_front, 1e-4), -0.90, 0.90))
            dphi = float(np.clip(_ang_diff(phi_t, phi_r), -0.45, 0.45))

            z_r_rel = float(np.clip((z_r - z_bot) / H, 0.30, 0.95))
            len_rel = float(np.clip((z_r - z_t) / H, 0.08, 0.65))
            w_r = float(np.clip(0.55 * (x_span_px / scale) / max(r_front, 1e-4), 0.06, 0.30))

            proposals.append((area, np.array([phi_r, z_r_rel, len_rel, dphi, 0.025, w_r, 0.015], dtype=np.float64)))

    proposals.sort(key=lambda t: t[0], reverse=True)
    # Deduplicate very close phi/z proposals
    uniq = []
    for area, lp in proposals:
        if all(abs(_ang_diff(lp[0], u[0])) > 0.14 or abs(lp[1] - u[1]) > 0.12 for u in uniq):
            uniq.append(lp)
        if len(uniq) >= 4:
            break
    return uniq


def fit_hair_arm(fit_masks, fit_yaws, target, scale, size=128, arm="arm3_compositional", max_locks=7, hole_weight=0.40):
    """
    Fit matched-budget (<= 1,680 T) hair model strictly from 6 level masks + camera poses.
    """
    t0 = time.perf_counter()
    # Use clean significant interior holes during fitting
    fit_holes = [extract_significant_holes(m, min_area=max(12, int(size * size * 0.0008)), min_frac=0.04) for m in fit_masks]
    env = infer_mask_only_envelope(fit_masks, fit_yaws, target, scale, size=size)

    open_arch = (arm != "arm1_radial_closed")
    nape_lining = (arm != "arm1_radial_closed")
    if arm == "arm1_radial_closed":
        n_rings, n_az = 18, 36  # 1,260 T
    elif arm == "arm2_arched_shell":
        n_rings, n_az = 16, 36  # 1,116 shell + 152 nape = 1,268 T
    else:
        n_rings, n_az = 15, 34  # 986 shell + 152 nape + up to 7*44 (308) locks = <= 1,446 T <= 1,680 T!

    n_p = 18 if open_arch else 14
    p_best = np.zeros(n_p, dtype=np.float64)
    if open_arch:
        p_best[14] = 0.12   # arch half-angle margin so face window opens cleanly
        p_best[15] = 0.05   # arch top lift slightly above hole top
        p_best[16] = 0.30   # arch sharpness
        p_best[17] = 0.00   # nape top right at main z_hole_bot!

    def eval_shell(p):
        s_tris, n_tris, info = build_radial_shell_mesh(
            env, p, open_front_arch=open_arch, include_nape_lining=nape_lining, n_rings=n_rings, n_az=n_az
        )
        comb = np.concatenate([s_tris, n_tris], axis=0) if len(n_tris) > 0 else s_tris
        preds = [rasterize_mask_fast(comb, target, scale, y, 0.0, size=size, backface_cull=True) for y in fit_yaws]
        loss, iou, hf = score_masks(preds, fit_masks, fit_holes, hole_weight=hole_weight)
        return loss, iou, hf, s_tris, n_tris, preds, info

    best_loss, best_iou, best_hf, shell_tris, nape_tris, shell_preds, best_info = eval_shell(p_best)
    eval_cnt = 1

    steps = np.array([
        0.07, 0.07, 0.06, 0.06, 0.05, 0.07,   # radial harmonics
        0.06, 0.06, 0.05, 0.05, 0.04, 0.04,   # hem harmonics
        0.04, 0.07,
    ] + ([0.16, 0.08, 0.55, 0.06] if open_arch else []), dtype=np.float64)

    # Stage 1: Coordinate pattern search on Layer 1 (shell + nape)
    # Optimize arch & nape first for faster convergence!
    param_order = ([14, 15, 17, 16, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13]
                   if open_arch else list(range(14)))
    for r_idx in range(3):
        sr = 0.5 ** r_idx
        improved = False
        for k in param_order:
            st = steps[k] * sr
            for sgn in (+1.0, -1.0):
                p_try = p_best.copy()
                p_try[k] += sgn * st
                loss, iou, hf, s_tr, n_tr, pr, inf = eval_shell(p_try)
                eval_cnt += 1
                if loss < best_loss - 1e-5:
                    best_loss, best_iou, best_hf = loss, iou, hf
                    p_best, shell_tris, nape_tris, shell_preds, best_info = p_try, s_tr, n_tr, pr, inf
                    improved = True
                    break
        if not improved and r_idx >= 1:
            break

    locks_best = []
    lock_tris_list = []
    lock_preds_list = []

    if arm == "arm3_compositional":
        # Stage 2: Incremental-Cached Greedy Forward Lock Addition (25x faster!)
        l_steps = np.array([0.12, 0.08, 0.12, 0.14, 0.045, 0.07, 0.045], dtype=np.float64)

        def union_masks(base_list, extra_list):
            return [a | b for a, b in zip(base_list, extra_list)]

        def render_lock(lp):
            ltr = build_editable_lock_ribbon(env, lp, n_seg=6, n_prof=4)
            lpr = [rasterize_mask_fast(ltr, target, scale, y, 0.0, size=size, backface_cull=True) for y in fit_yaws]
            return ltr, lpr

        curr_preds = list(shell_preds)

        for _step in range(max_locks):
            cands = propose_lock_from_residual(env, curr_preds, fit_masks, fit_yaws, target, scale, size=size)
            if not cands:
                break

            # Evaluate each proposed seed and pick the best seed to refine
            best_cand_loss = best_loss
            best_cand_lp = None
            best_cand_tr = None
            best_cand_pr = None
            best_cand_iou = best_iou
            best_cand_hf = best_hf

            for lp_init in cands:
                lp = lp_init.copy()
                ltr, lpr = render_lock(lp)
                comb_pr = union_masks(curr_preds, lpr)
                c_loss, c_iou, c_hf = score_masks(comb_pr, fit_masks, fit_holes, hole_weight=hole_weight)
                eval_cnt += 1

                # Fast 3-round incremental coordinate optimization on this single lock (44 T only!)
                for r_idx in range(3):
                    sr = 0.5 ** r_idx
                    for pk in (0, 2, 5, 1, 3, 4, 6):
                        st = l_steps[pk] * sr
                        for sgn in (+1.0, -1.0):
                            lp_t = lp.copy()
                            lp_t[pk] += sgn * st
                            tr_t, pr_t = render_lock(lp_t)
                            loss_t, iou_t, hf_t = score_masks(union_masks(curr_preds, pr_t), fit_masks, fit_holes, hole_weight=hole_weight)
                            eval_cnt += 1
                            if loss_t < c_loss - 1e-5:
                                c_loss, c_iou, c_hf = loss_t, iou_t, hf_t
                                lp, ltr, lpr = lp_t, tr_t, pr_t
                                break

                if c_loss < best_cand_loss:
                    best_cand_loss, best_cand_iou, best_cand_hf = c_loss, c_iou, c_hf
                    best_cand_lp, best_cand_tr, best_cand_pr = lp, ltr, lpr

            # Accept lock ONLY if it meaningfully improves the 6-view hole-aware fit loss!
            if best_cand_lp is not None and (best_loss - best_cand_loss) >= 0.0007:
                locks_best.append(best_cand_lp)
                lock_tris_list.append(best_cand_tr)
                lock_preds_list.append(best_cand_pr)
                curr_preds = union_masks(curr_preds, best_cand_pr)
                best_loss, best_iou, best_hf = best_cand_loss, best_cand_iou, best_cand_hf
            else:
                break

        # Stage 3: Joint Multi-Lock Polish (2 passes) + Final Layer-1 Arch/Nape Polish (against cached locks!)
        if locks_best:
            for r_idx in range(2):
                sr = 0.45 * (0.5 ** r_idx)
                for li in range(len(locks_best)):
                    # Build cached mask of shell + all OTHER locks
                    others = [m.copy() for m in shell_preds]
                    for lj, lpr in enumerate(lock_preds_list):
                        if lj != li:
                            others = union_masks(others, lpr)
                    lp = locks_best[li].copy()
                    for pk in (0, 2, 5, 3, 1, 4, 6):
                        st = l_steps[pk] * sr
                        for sgn in (+1.0, -1.0):
                            lp_t = lp.copy()
                            lp_t[pk] += sgn * st
                            tr_t, pr_t = render_lock(lp_t)
                            loss_t, iou_t, hf_t = score_masks(union_masks(others, pr_t), fit_masks, fit_holes, hole_weight=hole_weight)
                            eval_cnt += 1
                            if loss_t < best_loss - 1e-5:
                                best_loss, best_iou, best_hf = loss_t, iou_t, hf_t
                                lp = lp_t
                                locks_best[li] = lp_t
                                lock_tris_list[li] = tr_t
                                lock_preds_list[li] = pr_t
                                break

            # Cache union of all locks, then polish key shell+nape controls!
            all_locks_pr = [np.zeros((size, size), dtype=bool) for _ in fit_yaws]
            for lpr in lock_preds_list:
                all_locks_pr = union_masks(all_locks_pr, lpr)

            for k in (14, 15, 17, 16, 0, 1, 6, 7):
                st = steps[k] * 0.35
                for sgn in (+1.0, -1.0):
                    p_try = p_best.copy()
                    p_try[k] += sgn * st
                    s_tr, n_tr, inf = build_radial_shell_mesh(
                        env, p_try, open_front_arch=True, include_nape_lining=True, n_rings=n_rings, n_az=n_az
                    )
                    comb_sn = np.concatenate([s_tr, n_tr], axis=0) if len(n_tr) > 0 else s_tr
                    sn_pr = [rasterize_mask_fast(comb_sn, target, scale, y, 0.0, size=size, backface_cull=True) for y in fit_yaws]
                    loss_t, iou_t, hf_t = score_masks(union_masks(sn_pr, all_locks_pr), fit_masks, fit_holes, hole_weight=hole_weight)
                    eval_cnt += 1
                    if loss_t < best_loss - 1e-5:
                        best_loss, best_iou, best_hf = loss_t, iou_t, hf_t
                        p_best, shell_tris, nape_tris, shell_preds, best_info = p_try, s_tr, n_tr, sn_pr, inf
                        break

    parts = [shell_tris]
    if len(nape_tris) > 0:
        parts.append(nape_tris)
    parts.extend(lock_tris_list)
    full_tris = np.concatenate(parts, axis=0)

    elapsed = time.perf_counter() - t0
    return {
        "arm": arm,
        "tris_xyz": full_tris,
        "parts_tris": {
            "cranial_shell": shell_tris,
            "nape_inner_lining": nape_tris,
            "locks": lock_tris_list,
        },
        "n_tris": int(len(full_tris)),
        "shell_tris": int(best_info["shell_tris"]),
        "nape_tris": int(best_info["nape_tris"]),
        "n_active_locks": len(locks_best),
        "n_controls": int(n_p + 7 * len(locks_best)),
        "fit_iou": round(best_iou, 5),
        "fit_hole_fill": round(best_hf, 5),
        "fit_loss": round(best_loss, 5),
        "eval_calls": eval_cnt,
        "runtime_sec": round(elapsed, 3),
        "env": env,
        "shell_params": p_best.tolist(),
        "lock_params": [x.tolist() for x in locks_best],
    }


def export_grouped_obj(result, out_path):
    """Export artist-editable multi-group Wavefront OBJ (cranial_shell, nape_inner_lining, hair_lock_01..K)."""
    lines = ["# Animaker Q3/e4 Compositional Layered Editable Hair (Pure CPU, Mask-Only)"]
    v_offset = 1
    named_parts = [("cranial_shell", result["parts_tris"]["cranial_shell"])]
    if len(result["parts_tris"]["nape_inner_lining"]) > 0:
        named_parts.append(("nape_inner_lining", result["parts_tris"]["nape_inner_lining"]))
    for idx, ltr in enumerate(result["parts_tris"]["locks"], 1):
        named_parts.append((f"hair_lock_{idx:02d}", ltr))

    for name, tris in named_parts:
        lines.append(f"g {name}")
        lines.append(f"o {name}")
        # Deduplicate vertices within each part for clean connected manifold export
        pts = tris.reshape(-1, 3)
        keys = np.round(pts * 1e6).astype(np.int64)
        uniq_map = {}
        uniq_v = []
        tri_idx = []
        for t in range(len(tris)):
            f_ids = []
            for c in range(3):
                k = (int(keys[t * 3 + c, 0]), int(keys[t * 3 + c, 1]), int(keys[t * 3 + c, 2]))
                if k not in uniq_map:
                    uniq_map[k] = len(uniq_v) + v_offset
                    uniq_v.append(tris[t, c])
                f_ids.append(uniq_map[k])
            tri_idx.append(f_ids)
        for v in uniq_v:
            lines.append(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}")
        for a, b, c in tri_idx:
            lines.append(f"f {a} {b} {c}")
        v_offset += len(uniq_v)
    with open(out_path, "w") as f:
        f.write("\n".join(lines) + "\n")
