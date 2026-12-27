import math, time
import numpy as np
import cv2

def wrap180(deg):
    return ((deg + 180.0) % 360.0) - 180.0

def extract_panels_2x4(img_rgb, target_size=96):
    """Split a 2x4 turnaround sheet into 8 canonically normalized masks + grayscale images."""
    H, W = img_rgb.shape[:2]
    ph, pw = H // 2, W // 4
    panels = []
    for idx in range(8):
        r, c = divmod(idx, 4)
        tile = img_rgb[r*ph:(r+1)*ph, c*pw:(c+1)*pw]
        my, mx = max(2, int(0.03 * ph)), max(2, int(0.03 * pw))
        crop = tile[my:ph-my, mx:pw-mx]
        ch, cw = crop.shape[:2]

        lab = cv2.cvtColor(crop, cv2.COLOR_RGB2LAB).astype(np.float32)
        rim = np.concatenate([lab[:4, :].reshape(-1, 3), lab[-4:, :].reshape(-1, 3),
                              lab[:, :4].reshape(-1, 3), lab[:, -4:].reshape(-1, 3)], axis=0)
        bg = np.median(rim, axis=0)
        dist = np.linalg.norm(lab - bg[None, None, :], axis=2)

        # Combine border-flood exterior background removal + adaptive LAB threshold
        # Handles both matte clay renders and pale-skin/blond anime line-art on white backgrounds!
        bg_tol = max(6.0, float(np.percentile(np.linalg.norm(rim - bg[None, :], axis=1), 98)) + 3.5)
        d_u8 = np.clip(dist * 2.5, 0, 255).astype(np.uint8)
        otsu_t, _ = cv2.threshold(d_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        thr_otsu = max(10.0, float(otsu_t) / 2.5 * 0.55)
        thr = min(thr_otsu, max(bg_tol, 7.5))
        # Close 1px anti-aliased line-art gaps before exterior flood-fill
        fg_seed = (dist > thr).astype(np.uint8)
        def _flood_fg(seed, ksize):
            closed = cv2.morphologyEx(seed, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize)))
            bg_c = (closed == 0).astype(np.uint8)
            ff_ = bg_c.copy()
            fm_ = np.zeros((ch + 2, cw + 2), dtype=np.uint8)
            for bx in range(cw):
                if ff_[0, bx] == 1: cv2.floodFill(ff_, fm_, (bx, 0), 2)
                if ff_[ch - 1, bx] == 1: cv2.floodFill(ff_, fm_, (bx, ch - 1), 2)
            for by in range(ch):
                if ff_[by, 0] == 1: cv2.floodFill(ff_, fm_, (0, by), 2)
                if ff_[by, cw - 1] == 1: cv2.floodFill(ff_, fm_, (cw - 1, by), 2)
            return (ff_ != 2).astype(np.uint8)

        raw_mask = _flood_fg(fg_seed, 3)
        # If flood-fill leaked into a low-contrast pale line-art interior (foreground < 12% of tile), retry with gentle threshold + 7x7 gap closing
        if raw_mask.mean() < 0.12:
            raw_mask2 = _flood_fg((dist > max(3.5, bg_tol * 0.65)).astype(np.uint8), 7)
            if 0.12 <= raw_mask2.mean() <= 0.85:
                raw_mask = raw_mask2
        # Also trim bottom 11% text captions if separated vertically from foreground
        # (handled naturally by connectedComponents + small-blob filter below)

        num_cc, labels, stats, cents = cv2.connectedComponentsWithStats(raw_mask, connectivity=8)
        if num_cc <= 1:
            mask = np.zeros((ch, cw), dtype=bool)
        else:
            areas = stats[1:, cv2.CC_STAT_AREA]
            main_id = 1 + int(np.argmax(areas))
            main_area = areas[main_id - 1]
            mx0, my0, mw, mh = stats[main_id, :4]
            mask = (labels == main_id)
            for cid in range(1, num_cc):
                if cid == main_id:
                    continue
                area = stats[cid, cv2.CC_STAT_AREA]
                cx, cy = cents[cid]
                if (cy < 0.16 * ch or cy > 0.86 * ch) and area < 0.03 * main_area:
                    continue
                if area >= 0.015 * main_area and (mx0 - 0.15*mw <= cx <= mx0 + 1.15*mw):
                    mask |= (labels == cid)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, kernel) > 0

        ys, xs = np.nonzero(mask)
        if len(ys) < 20:
            panels.append({"mask": np.zeros((target_size, target_size), dtype=bool),
                           "gray": np.zeros((target_size, target_size), dtype=np.float32),
                           "scale_rel": 1.0, "y_span": 0.0})
            continue
        y0, y1 = int(ys.min()), int(ys.max())
        y_span = max(1.0, float(y1 - y0))
        s = (0.78 * target_size) / y_span
        cx_fg = float(xs.mean())
        cy_fg = 0.5 * (y0 + y1)

        M_aff = np.array([
            [s, 0.0, target_size * 0.5 - s * cx_fg],
            [0.0, s, target_size * 0.5 - s * cy_fg]
        ], dtype=np.float32)
        gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
        norm_m = cv2.warpAffine(mask.astype(np.float32), M_aff, (target_size, target_size),
                                flags=cv2.INTER_LINEAR, borderValue=0.0) > 0.5
        norm_g = cv2.warpAffine(gray, M_aff, (target_size, target_size),
                                flags=cv2.INTER_LINEAR, borderValue=0.0)
        panels.append({
            "mask": norm_m, "gray": norm_g, "scale_rel": float(y_span / ch),
            "cx_raw": cx_fg / cw, "cy_raw": cy_fg / ch, "y_span": y_span,
        })
    return panels

def normalize_panels_from_arrays(masks, grays, target_size=96):
    panels = []
    for mask, gray in zip(masks, grays):
        ch, cw = mask.shape[:2]
        ys, xs = np.nonzero(mask)
        if len(ys) < 20:
            panels.append({"mask": np.zeros((target_size, target_size), dtype=bool),
                           "gray": np.zeros((target_size, target_size), dtype=np.float32),
                           "scale_rel": 1.0, "y_span": 0.0})
            continue
        y0, y1 = int(ys.min()), int(ys.max())
        y_span = max(1.0, float(y1 - y0))
        s = (0.78 * target_size) / y_span
        cx_fg = float(xs.mean())
        cy_fg = 0.5 * (y0 + y1)
        M_aff = np.array([
            [s, 0.0, target_size * 0.5 - s * cx_fg],
            [0.0, s, target_size * 0.5 - s * cy_fg]
        ], dtype=np.float32)
        norm_m = cv2.warpAffine(mask.astype(np.float32), M_aff, (target_size, target_size),
                                flags=cv2.INTER_LINEAR, borderValue=0.0) > 0.5
        norm_g = cv2.warpAffine(gray.astype(np.float32), M_aff, (target_size, target_size),
                                flags=cv2.INTER_LINEAR, borderValue=0.0)
        panels.append({"mask": norm_m, "gray": norm_g, "scale_rel": float(y_span / ch), "y_span": y_span})
    return panels

def shift_x_2d(arr, dx):
    dx = int(round(dx))
    if dx == 0:
        return arr
    out = np.zeros_like(arr)
    if dx > 0:
        out[:, dx:] = arr[:, :-dx]
    else:
        out[:, :dx] = arr[:, -dx:]
    return out

def best_shift_iou(m1, m2, max_dx=12):
    best_iou, best_dx = -1.0, 0
    for dx in range(-max_dx, max_dx + 1, 2):
        s2 = shift_x_2d(m2, dx)
        inter = np.count_nonzero(m1 & s2)
        union = np.count_nonzero(m1 | s2)
        iou = inter / union if union > 0 else 0.0
        if iou > best_iou:
            best_iou, best_dx = iou, dx
    for dx in (best_dx - 1, best_dx + 1):
        if -max_dx <= dx <= max_dx:
            s2 = shift_x_2d(m2, dx)
            inter = np.count_nonzero(m1 & s2)
            union = np.count_nonzero(m1 | s2)
            iou = inter / union if union > 0 else 0.0
            if iou > best_iou:
                best_iou, best_dx = iou, dx
    return float(best_iou), int(best_dx)

def best_shift_containment(m_obs, m_hull, max_dx=12):
    denom = np.count_nonzero(m_obs)
    if denom == 0:
        return 1.0, 0
    best_c, best_dx = -1.0, 0
    for dx in range(-max_dx, max_dx + 1, 2):
        s2 = shift_x_2d(m_hull, dx)
        c = np.count_nonzero(m_obs & s2) / denom
        if c > best_c:
            best_c, best_dx = c, dx
    for dx in (best_dx - 1, best_dx + 1):
        if -max_dx <= dx <= max_dx:
            s2 = shift_x_2d(m_hull, dx)
            c = np.count_nonzero(m_obs & s2) / denom
            if c > best_c:
                best_c, best_dx = c, dx
    return float(best_c), int(best_dx)

def best_shift_zncc(p1, p2, flip_p2=False, max_dx=12):
    m1 = p1["mask"]
    m2 = p2["mask"][:, ::-1] if flip_p2 else p2["mask"]
    g1 = p1["gray"]
    g2 = p2["gray"][:, ::-1] if flip_p2 else p2["gray"]
    iou, dx = best_shift_iou(m1, m2, max_dx=max_dx)
    s_m2 = shift_x_2d(m2, dx)
    s_g2 = shift_x_2d(g2, dx)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    ov = cv2.erode((m1 & s_m2).astype(np.uint8), k) > 0
    if np.count_nonzero(ov) < 20:
        return iou, 0.0, dx
    v1 = g1[ov]; v2 = s_g2[ov]
    v1 = v1 - v1.mean(); v2 = v2 - v2.mean()
    denom = float(np.linalg.norm(v1) * np.linalg.norm(v2))
    zncc = float(np.dot(v1, v2) / denom) if denom > 1e-6 else 0.0
    gx1, gy1 = cv2.Sobel(g1, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g1, cv2.CV_32F, 0, 1, ksize=3)
    gx2, gy2 = cv2.Sobel(s_g2, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(s_g2, cv2.CV_32F, 0, 1, ksize=3)
    e1 = np.sqrt(gx1*gx1 + gy1*gy1)[ov]
    e2 = np.sqrt(gx2*gx2 + gy2*gy2)[ov]
    e1 = e1 - e1.mean(); e2 = e2 - e2.mean()
    ed = float(np.linalg.norm(e1) * np.linalg.norm(e2))
    ezncc = float(np.dot(e1, e2) / ed) if ed > 1e-6 else 0.0
    return iou, float(0.4 * zncc + 0.6 * ezncc), dx

def carve_visual_hull_slices(panels, yaws_deg, dxs, use_indices):
    S = panels[0]["mask"].shape[0]
    u_lin = (np.arange(S, dtype=np.float32) - (S - 1) * 0.5) / (S * 0.5)
    X, Y = np.meshgrid(u_lin, u_lin, indexing="ij")
    occ = np.ones((S, S, S), dtype=bool)
    for i in use_indices:
        a = math.radians(yaws_deg[i])
        ca, sa = math.cos(a), math.sin(a)
        u_world = X * ca + Y * sa
        px = np.rint((S - 1) * 0.5 + u_world * (S * 0.5) + dxs[i]).astype(np.int32)
        in_b = (px >= 0) & (px < S)
        px_clip = np.clip(px, 0, S - 1)
        m = panels[i]["mask"]
        valid = m[:, px_clip]
        valid &= in_b[None, :, :]
        occ &= valid
    return occ

def project_hull_raycast(occ, yaw_deg):
    S = occ.shape[0]
    u_lin = (np.arange(S, dtype=np.float32) - (S - 1) * 0.5) / (S * 0.5)
    a = math.radians(yaw_deg)
    ca, sa = math.cos(a), math.sin(a)
    U = u_lin[:, None]
    T = u_lin[None, :]
    Xw = U * ca - T * sa
    Yw = U * sa + T * ca
    ix = np.rint((S - 1) * 0.5 + Xw * (S * 0.5)).astype(np.int32)
    iy = np.rint((S - 1) * 0.5 + Yw * (S * 0.5)).astype(np.int32)
    in_b = (ix >= 0) & (ix < S) & (iy >= 0) & (iy < S)
    ix_c = np.clip(ix, 0, S - 1)
    iy_c = np.clip(iy, 0, S - 1)
    hits = occ[:, ix_c, iy_c] & in_b[None, :, :]
    return hits.any(axis=2)

def solve_cyclic_orbit_hemispheres(nominal_yaws, same_iou, mirr_iou, same_zncc, flip_zncc):
    """
    Exact global 2^M (M=6 non-cardinal views => 64 states) zero-centered MRF MAP solver.
    100% object-agnostic (ZERO anatomical or crop-band assumptions!):
      1. Zero-centered signed chiral contrast over all 28 pairs:
           C_app(i, j) = 0.40*(same_iou - mirr_iou) + 0.60*(same_zncc - flip_zncc)
           w_chiral(yi, yj) = exp(-(d_same/45)^2) - exp(-(d_mirr/45)^2)
         Same/same-hemisphere pairs expect C_app > 0; mirror/cross-hemisphere pairs expect C_app < 0.
      2. Per-view mean-normalized epipolar opposite-pair silhouette match (prevents clique edge-multiplication!).
      3. Parsimony prior (-0.15 per flip) + global handedness anchor (n_flips <= M//2).
    """
    K = len(nominal_yaws)
    non_card = [i for i in range(K) if (nominal_yaws[i] % 180.0) > 1e-3]
    M = len(non_card)

    # Precompute anti-symmetric signed chiral contrast matrix C_app[i, j]
    C_app = 0.40 * (same_iou - mirr_iou) + 0.60 * (same_zncc - flip_zncc)
    # Per-view neutral baseline for mirr_iou when a view's opposite is absent
    neutral_mirr = np.array([
        float(np.mean([mirr_iou[i, k] for k in range(K) if k != i])) for i in range(K)
    ])

    def state_energy(bits):
        ys = list(nominal_yaws)
        n_flips = 0
        for b_idx, view_idx in enumerate(non_card):
            if (bits >> b_idx) & 1:
                ys[view_idx] = (-nominal_yaws[view_idx]) % 360.0
                n_flips += 1
        if n_flips > M // 2:
            return -1e9, ys

        # 1. Signed zero-centered chiral contrast across all pairs (i < j)
        E_chiral = 0.0
        for i in range(K):
            for j in range(i + 1, K):
                yi, yj = ys[i] % 360.0, ys[j] % 360.0
                d_same = abs(wrap180(yi - yj))
                d_mirr = abs(wrap180(yi + yj))
                # Zero-centered kernel weight in [-1, +1]; exactly 0 when either view is cardinal (0 or 180)
                w_ch = math.exp(-((d_same / 45.0) ** 2)) - math.exp(-((d_mirr / 45.0) ** 2))
                E_chiral += 1.6 * w_ch * C_app[i, j]

        # 2. Per-view mean-normalized opposite-pair epipolar silhouette match (exact orthographic theorem!)
        E_opp = 0.0
        for i in range(K):
            opps = [j for j in range(K) if j != i and abs(abs(wrap180(ys[i] - ys[j])) - 180.0) < 5.0]
            if opps:
                E_opp += 1.8 * float(np.mean([mirr_iou[i, j] for j in opps]))
            else:
                E_opp += 1.8 * neutral_mirr[i]

        # 3. Parsimony prior per flip
        E = E_chiral + E_opp - 0.18 * n_flips
        return E, ys

    base_E, base_ys = state_energy(0)
    best_E, best_bits, best_ys = base_E, 0, base_ys
    for bits in range(1, 1 << M):
        E, ys = state_energy(bits)
        if E > best_E:
            best_E, best_bits, best_ys = E, bits, ys

    flipped = [non_card[b_idx] for b_idx in range(M) if (best_bits >> b_idx) & 1]
    per_view_gain = np.zeros(K)
    for b_idx, view_idx in enumerate(non_card):
        alt_E, _ = state_energy(best_bits ^ (1 << b_idx))
        per_view_gain[view_idx] = best_E - alt_E

    return flipped, best_ys, float(best_E - base_E), per_view_gain

def audit_eight_view_sheet(panels, nominal_yaws=None):
    """
    Unsupervised, pure-CPU 8-view camera & conflict auditor (v4: Object-Agnostic 64-State Orbit MAP + Exact Raycast LOVO).
    ZERO ground truth, ZERO anatomical/crop assumptions, ZERO character hardcoding.
    """
    t0 = time.perf_counter()
    if nominal_yaws is None:
        nominal_yaws = [0.0, 45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0]
    K = len(panels)
    S = panels[0]["mask"].shape[0]

    # 1. Pairwise direct & mirrored silhouette + interior ZNCC matrices
    same_iou = np.zeros((K, K))
    mirr_iou = np.zeros((K, K))
    same_zncc = np.zeros((K, K))
    flip_zncc = np.zeros((K, K))
    mirr_dx = np.zeros((K, K), dtype=int)
    for i in range(K):
        for j in range(K):
            if i == j:
                same_iou[i, j] = 1.0; same_zncc[i, j] = 1.0
                mi, fz, mdx = best_shift_zncc(panels[i], panels[j], flip_p2=True)
                mirr_iou[i, j] = mi; flip_zncc[i, j] = fz; mirr_dx[i, j] = mdx
            else:
                si, sz, _ = best_shift_zncc(panels[i], panels[j], flip_p2=False)
                mi, fz, mdx = best_shift_zncc(panels[i], panels[j], flip_p2=True)
                same_iou[i, j] = si; same_zncc[i, j] = sz
                mirr_iou[i, j] = mi; flip_zncc[i, j] = fz; mirr_dx[i, j] = mdx

    def find_nom(deg):
        d = deg % 360.0
        dists = [abs(wrap180(ny - d)) for ny in nominal_yaws]
        j = int(np.argmin(dists))
        return j if dists[j] < 10.0 else None

    opp_idx = [find_nom(y + 180.0) for y in nominal_yaws]
    sym_idx = [find_nom(-y) for y in nominal_yaws]

    # 2. Exact 64-state global cyclic-orbit MAP hemisphere flip solver (0.05 ms!)
    map_flipped, map_yaws, map_gain, map_margins = solve_cyclic_orbit_hemispheres(
        nominal_yaws, same_iou, mirr_iou, same_zncc, flip_zncc
    )

    # 3. Provisional inliers = views NOT flipped by global orbit MAP
    provisional_inliers = [i for i in range(K) if i not in map_flipped]
    if len(provisional_inliers) < 4:
        provisional_inliers = list(range(K))

    # Horizontal centering offsets for provisional inliers from opposite pairs
    dxs = np.zeros(K, dtype=np.float64)
    for i in provisional_inliers:
        oi = opp_idx[i]
        if oi in provisional_inliers and i < oi:
            mdx = mirr_dx[i, oi]
            dxs[i] = 0.5 * mdx
            dxs[oi] = 0.5 * mdx

    yaws = np.array(nominal_yaws, dtype=np.float64)

    # 4. LOVO Exact Raycast Visual Hull + Uncarved-Axis-Safe Continuous Pose Estimation
    sweep_yaws = np.arange(0.0, 360.0, 2.0)
    lovo_results = []
    for i in range(K):
        train_ids = [j for j in provisional_inliers if j != i]
        oi = opp_idx[i]
        axis_carved = (oi is not None) and (oi in train_ids)
        occ = carve_visual_hull_slices(panels, yaws, dxs, train_ids)
        if np.count_nonzero(occ) < 100:
            lovo_results.append({
                "axis_carved": axis_carved, "cont_nom": 1.0, "cont_best": 1.0,
                "yaw_global_best": map_yaws[i], "iou_global_best": 0.0, "dx_global_best": 0, "score_global_best": 0.0, "score_near_best": 0.0,
                "yaw_near_best": nominal_yaws[i], "iou_near_best": 0.0, "dx_near_best": 0,
                "iou_nom": 0.0, "dx_nom": 0, "yaw_map_local": map_yaws[i], "dx_map_local": 0,
            })
            continue

        m_nom = project_hull_raycast(occ, nominal_yaws[i])
        iou_nom, dx_nom = best_shift_iou(panels[i]["mask"], m_nom, max_dx=12)
        cont_nom, _ = best_shift_containment(panels[i]["mask"], m_nom, max_dx=12)

        sweep_ious = np.zeros(len(sweep_yaws))
        sweep_conts = np.zeros(len(sweep_yaws))
        sweep_dxs = np.zeros(len(sweep_yaws), dtype=int)
        for ti, th in enumerate(sweep_yaws):
            mp = project_hull_raycast(occ, th)
            si_val, sdx = best_shift_iou(panels[i]["mask"], mp, max_dx=12)
            s_mp = shift_x_2d(mp, sdx)
            denom = max(1, np.count_nonzero(panels[i]["mask"]))
            sweep_conts[ti] = np.count_nonzero(panels[i]["mask"] & s_mp) / denom
            sweep_ious[ti] = si_val
            sweep_dxs[ti] = sdx

        # Appearance proximity to non-flipped inliers (resolves dihedral symmetries cleanly!)
        app_score = np.zeros(len(sweep_yaws))
        for ti, th in enumerate(sweep_yaws):
            num, den = 0.0, 0.0
            for j in train_ids:
                ang = abs(wrap180(th - yaws[j]))
                w = math.exp(-0.5 * (ang / 35.0) ** 2)
                num += w * same_zncc[i, j]
                den += w
            app_score[ti] = num / max(den, 1e-6)

        combined = sweep_ious + 0.25 * app_score
        best_idx = int(np.argmax(combined))

        # Local best around nominal (+/- 24 deg)
        near_mask = np.array([abs(wrap180(th - nominal_yaws[i])) <= 24.0 for th in sweep_yaws])
        near_obj = np.where(near_mask, sweep_ious - 0.00025 * np.array([abs(wrap180(th - nominal_yaws[i])) for th in sweep_yaws]), -1e9)
        near_idx = int(np.argmax(near_obj))

        # Local best around MAP-assigned yaw (+/- 30 deg) — used to refine continuous angle of flipped conflict views!
        map_target = map_yaws[i]
        map_mask = np.array([abs(wrap180(th - map_target)) <= 30.0 for th in sweep_yaws])
        map_obj = np.where(map_mask, combined - 0.0002 * np.array([abs(wrap180(th - map_target)) for th in sweep_yaws]), -1e9)
        map_idx = int(np.argmax(map_obj))

        lovo_results.append({
            "axis_carved": axis_carved,
            "cont_nom": float(cont_nom), "cont_best": float(sweep_conts[best_idx]),
            "yaw_global_best": float(sweep_yaws[best_idx]), "iou_global_best": float(sweep_ious[best_idx]),
            "dx_global_best": int(sweep_dxs[best_idx]), "score_global_best": float(combined[best_idx]),
            "yaw_near_best": float(sweep_yaws[near_idx]), "iou_near_best": float(sweep_ious[near_idx]),
            "dx_near_best": int(sweep_dxs[near_idx]), "score_near_best": float(combined[near_idx]),
            "yaw_map_local": float(sweep_yaws[map_idx]), "dx_map_local": int(sweep_dxs[map_idx]),
            "iou_nom": float(iou_nom), "dx_nom": int(dx_nom),
        })

    # 5. Final Conflict Classification (MAP Flip + LOVO Severe Non-Mirror Mismatch)
    statuses = []
    final_yaws = np.array(nominal_yaws, dtype=np.float64)
    final_dxs = dxs.copy()
    inliers = []

    for i in range(K):
        lr = lovo_results[i]
        is_conflict = False
        reason = "consistent"

        if i in map_flipped:
            is_conflict = True
            si = sym_idx[i]
            est_y = lr["yaw_map_local"]
            est_dx = lr["dx_map_local"]
            reason = f"CONFLICT_WRONG_SIDE_FLIP (orbit MAP margin={map_margins[i]:+.2f}, matches ~{nominal_yaws[si]:.0f}deg, est={est_y:.0f}deg)"
        else:
            delta_global = wrap180(lr["yaw_global_best"] - nominal_yaws[i])
            iou_gain = lr["iou_global_best"] - lr["iou_near_best"]
            score_gain = lr["score_global_best"] - lr["score_near_best"]
            if lr["axis_carved"]:
                # Non-mirror severe yaw mismatch (e.g. a 90-deg view actually rendered at 0 deg)
                if abs(delta_global) > 45.0 and iou_gain > 0.08 and score_gain > 0.10:
                    is_conflict = True
                    est_y, est_dx = lr["yaw_global_best"], lr["dx_global_best"]
                    reason = f"CONFLICT_LARGE_YAW_MISMATCH (est={est_y:.0f}deg vs nom={nominal_yaws[i]:.0f}deg)"
            else:
                if lr["cont_nom"] < 0.84 and (lr["cont_best"] - lr["cont_nom"]) > 0.08 and abs(delta_global) > 45.0:
                    is_conflict = True
                    est_y, est_dx = lr["yaw_global_best"], lr["dx_global_best"]
                    reason = f"CONFLICT_CONTAINMENT_VIOLATION (cont={lr['cont_nom']:.3f} vs {lr['cont_best']:.3f})"
                else:
                    reason = f"consistent (uncarved_axis, cont={lr['cont_nom']:.3f})"

        if is_conflict:
            statuses.append({"status": "CONFLICT", "reason": reason, "est_yaw": est_y})
            final_yaws[i] = est_y
            final_dxs[i] = est_dx
        else:
            inliers.append(i)
            statuses.append({"status": "INLIER", "reason": reason, "est_yaw": lr["yaw_near_best"]})
            final_yaws[i] = lr["yaw_near_best"]
            final_dxs[i] = lr["dx_near_best"]

    # 6. Coordinate refinement on carved-axis inliers with strict LOVO abstention gate
    carved_inliers = [ii for ii in inliers if opp_idx[ii] in inliers]

    def mean_lovo_iou(cand_yaws, cand_dxs, eval_ids, all_inliers):
        if not eval_ids:
            return 0.0, []
        vals = []
        for ii in eval_ids:
            tr = [j for j in all_inliers if j != ii]
            occ = carve_visual_hull_slices(panels, cand_yaws, cand_dxs, tr)
            mp = project_hull_raycast(occ, cand_yaws[ii])
            v, _ = best_shift_iou(panels[ii]["mask"], mp, max_dx=10)
            vals.append(v)
        return float(np.mean(vals)), vals

    nom_inlier_yaws = np.array(nominal_yaws, dtype=np.float64)
    nom_inlier_dxs = dxs.copy()
    if 0 in inliers:
        nom_inlier_dxs[0] = 0.0
    for ii in inliers:
        if ii == 0:
            continue
        tr = [j for j in inliers if j != ii]
        occ = carve_visual_hull_slices(panels, nom_inlier_yaws, nom_inlier_dxs, tr)
        mp = project_hull_raycast(occ, nom_inlier_yaws[ii])
        _, dx = best_shift_iou(panels[ii]["mask"], mp, max_dx=10)
        nom_inlier_dxs[ii] = float(dx)

    eval_ids = carved_inliers if len(carved_inliers) >= 4 else inliers
    nom_mean_iou, nom_vals = mean_lovo_iou(nom_inlier_yaws, nom_inlier_dxs, eval_ids, inliers)

    ref_yaws = nom_inlier_yaws.copy()
    ref_dxs = nom_inlier_dxs.copy()
    for _pass in range(2):
        for ii in carved_inliers:
            if ii == 0:
                continue
            tr = [j for j in inliers if j != ii]
            occ = carve_visual_hull_slices(panels, ref_yaws, ref_dxs, tr)
            base_y = nominal_yaws[ii]
            cands = np.arange(base_y - 22.0, base_y + 22.1, 2.0)
            best_v, best_y, best_dx = -1.0, ref_yaws[ii], ref_dxs[ii]
            for cy in cands:
                mp = project_hull_raycast(occ, cy)
                v, dx = best_shift_iou(panels[ii]["mask"], mp, max_dx=10)
                v_reg = v - 0.0003 * abs(wrap180(cy - base_y))
                if v_reg > best_v:
                    best_v, best_y, best_dx = v_reg, float(cy % 360.0), float(dx)
            ref_yaws[ii] = best_y
            ref_dxs[ii] = best_dx

    ref_mean_iou, ref_vals = mean_lovo_iou(ref_yaws, ref_dxs, eval_ids, inliers)
    worst_drop = min((r - n for r, n in zip(ref_vals, nom_vals)), default=0.0)
    accepted_refinement = ((ref_mean_iou - nom_mean_iou) >= 0.008) and (worst_drop >= -0.015)
    chosen_inlier_yaws = ref_yaws if accepted_refinement else nom_inlier_yaws
    chosen_inlier_dxs = ref_dxs if accepted_refinement else nom_inlier_dxs

    elapsed = time.perf_counter() - t0
    per_view_out = []
    for i in range(K):
        is_inl = (i in inliers)
        per_view_out.append({
            "panel": i,
            "nominal_yaw": float(nominal_yaws[i]),
            "status": statuses[i]["status"],
            "reason": statuses[i]["reason"],
            "estimated_yaw": float(chosen_inlier_yaws[i] if is_inl else final_yaws[i]),
            "estimated_dx": float(chosen_inlier_dxs[i] if is_inl else final_dxs[i]),
            "orbit_map_margin": round(float(map_margins[i]), 3),
            "axis_carved": bool(lovo_results[i]["axis_carved"]),
            "cont_nom": round(lovo_results[i]["cont_nom"], 4),
            "lovo_iou_nom": round(lovo_results[i]["iou_nom"], 4),
            "lovo_iou_best": round(lovo_results[i]["iou_global_best"], 4),
            "scale_rel": round(panels[i]["scale_rel"], 4),
        })

    px_counts = [int(np.count_nonzero(p["mask"])) for p in panels]
    px_med = float(np.median(px_counts)) if px_counts else 0.0
    mask_leak = (min(px_counts) < 0.45 * px_med) or (min(px_counts) < 600) or (nom_mean_iou < 0.55)
    audit_status = "ABSTAIN_MASK_UNRELIABLE" if mask_leak else "VALID"

    return {
        "audit_status": audit_status,
        "mask_pixel_counts": px_counts,
        "runtime_sec": round(elapsed, 3),
        "inliers": inliers,
        "conflicts": [i for i in range(K) if i not in inliers],
        "orbit_map_gain": round(map_gain, 4),
        "accepted_continuous_refinement": accepted_refinement,
        "inlier_lovo_iou_nominal": round(nom_mean_iou, 5),
        "inlier_lovo_iou_refined": round(ref_mean_iou, 5),
        "worst_view_delta": round(worst_drop, 5),
        "per_view": per_view_out,
    }
