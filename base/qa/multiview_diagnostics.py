"""Post-registration multi-view diagnostics. No fitting, no inferred reference depth.
Consumes actual RGB + semantic silhouette masks and labelled reference observations.
Only diagnoses displayed projection errors; not an artistic, topology or clearance gate.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import re
import shutil
import tempfile
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as ndi

RED = np.array([225, 40, 64], dtype=np.uint8)
CYAN = np.array([13, 157, 235], dtype=np.uint8)
UNKNOWN = np.array([115, 116, 120], dtype=np.uint8)
YELLOW = np.array([255, 215, 40], dtype=np.uint8)
MAX_PIXELS = 4_194_304
MAX_VIEWS = 24
MAX_TOTAL_PIXELS = 12_582_912
WIRE_COLOR = np.array([184, 34, 196], dtype=np.uint8)


def fail(message):
    raise ValueError(message)


def finite_number(n, key, positive=False):
    if type(n) not in (int, float) or not math.isfinite(n) or (positive and n <= 0):
        fail(f"{key}: expected {'positive ' if positive else ''}finite number")
    return float(n)


def nonempty(s, key):
    if not isinstance(s, str) or not s.strip() or len(s) > 1000:
        fail(f'{key}: expected nonempty text')
    return s


def obj(o, required, optional=(), name='object'):
    if not isinstance(o, dict) or set(required) - o.keys() or o.keys() - (set(required) | set(optional)):
        fail(f'{name}: missing or unexpected fields')
    return o


def no_duplicate_keys(pairs):
    out = {}
    for k, v in pairs:
        if k in out:
            fail('duplicate JSON key: ' + k)
        out[k] = v
    return out


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def binary_image(p):
    with Image.open(p) as im:
        if im.width <= 0 or im.height <= 0 or im.width * im.height > MAX_PIXELS:
            fail(f'{p}: invalid or oversized raster')
        if im.mode not in ('1', 'L'):
            fail(f'{p}: mask must be 1-bit or L grayscale (no implicit color/alpha/threshold)')
        a = np.asarray(im.convert('L'), dtype=np.uint8)
    if np.any((a != 0) & (a != 255)):
        fail(f'{p}: mask is not binary 0/255')
    return a == 255


def rgb_image(p):
    with Image.open(p) as im:
        if im.width <= 0 or im.height <= 0 or im.width * im.height > MAX_PIXELS:
            fail(f'{p}: invalid or oversized raster')
        if im.mode == 'RGBA' and im.getchannel('A').getextrema()==(255,255):
            return im.convert('RGB') # lossless removal of constant opaque alpha
        if im.mode != 'RGB':
            fail(f'{p}: expected registered RGB or completely opaque RGBA; no implicit compositing')
        return im.copy()


def observed_distances(samples, targets, valid):
    """Pixel-centre Euclidean distance to observed target samples within each
    connected valid region. Unknown target support remains NaN. Not a surface
    distance and not a geodesic (the straight segment can cross a masked hole)."""
    out = np.full(samples.shape, np.nan, dtype=np.float32)
    # 4-connected valid regions prevent a missing strip from matching the other side.
    labels, n = ndi.label(valid)
    for k, sl in enumerate(ndi.find_objects(labels), 1):
        if sl is None:
            continue
        region = labels[sl] == k
        a, b = samples[sl] & region, targets[sl] & region
        if a.any() and b.any():
            values = ndi.distance_transform_edt(~b)
            out[sl][a] = values[a]
    return out


def stats(arr, sample):
    n = int(sample.sum())
    values = arr[sample & np.isfinite(arr)]
    v = lambda x: float(np.round(x, 5))
    return {'samples': n, 'measured': int(values.size),
            'unmeasured': n - int(values.size),
            'mean_px': v(values.mean()) if values.size else None,
            'median_px': v(np.median(values)) if values.size else None,
            'p95_px': v(np.percentile(values, 95)) if values.size else None,
            'max_px': v(values.max()) if values.size else None}


def max_axis_run(mask):
    # Maximum contiguous discrepant run in each horizontal raster row. This
    # is a directional projected width, distinct from nearest-Euclidean error.
    # The vertical equivalent is calculated on the transpose.
    largest=0
    for row in mask:
        ends=np.flatnonzero(np.diff(np.r_[False,row,False]))
        if len(ends):largest=max(largest,int((ends[1::2]-ends[::2]).max()))
    return largest


def analyze(ref, model, valid, min_region_pixels=4):
    if (ref.dtype != np.bool_ or model.dtype != np.bool_ or valid.dtype != np.bool_
            or ref.ndim != 2 or ref.shape != model.shape or model.shape != valid.shape
            or not ref.size or ref.size > MAX_PIXELS):
        fail('analyze expects matched bounded binary 2D bool arrays')
    if type(min_region_pixels) is not int or min_region_pixels <= 0:
        fail('min region pixels must be positive integer')
    if not valid.any():
        fail('no observable pixel: use source_kind=unobserved')
    missing, extra = valid & ref & ~model, valid & model & ~ref
    intersection, union = valid & ref & model, valid & (ref | model)
    # The outer image edge and masked neighbors are not observable contour boundaries.
    known_interior = ndi.binary_erosion(valid, border_value=0)
    rb = ref & ~ndi.binary_erosion(ref, border_value=1) & known_interior
    mb = model & ~ndi.binary_erosion(model, border_value=1) & known_interior
    rdist = observed_distances(rb, mb, known_interior)
    mdist = observed_distances(mb, rb, known_interior)
    missd = observed_distances(missing, model & valid, valid)
    extrad = observed_distances(extra, ref & valid, valid)
    # A 2D enclosed opening is only a defect where the source visibly expects coverage.
    gaps = ndi.binary_fill_holes(model) & ~model & missing
    components = []
    for sign, mask, dist in [('source_only', missing, missd), ('model_only', extra, extrad)]:
        labels, _ = ndi.label(mask, structure=np.ones((3, 3), dtype=bool))
        for k, sl in enumerate(ndi.find_objects(labels), 1):
            if sl is None:
                continue
            selected = labels[sl] == k
            area = int(selected.sum())
            if area < min_region_pixels:
                continue
            values = dist[sl][selected]
            measured = values[np.isfinite(values)]
            y, x = sl
            components.append({'kind': sign, 'bbox_xyxy': [int(x.start), int(y.start), int(x.stop), int(y.stop)],
                               'area_px': area, 'measured_pixels': int(measured.size),
                               'max_horizontal_run_px': max_axis_run(selected), 'max_vertical_run_px':max_axis_run(selected.T),
                               'max_distance_px': float(np.round(measured.max(), 5)) if measured.size else None,
                               'enclosed_gap_px': int((selected & gaps[sl]).sum()) if sign == 'source_only' else 0})
    # Sort by visible area, not a score that pretends to quantify likeness.
    components.sort(key=lambda c: (-c['area_px'], c['bbox_xyxy'], c['kind']))
    metrics = {'raster_pixels': int(ref.size), 'observable_pixels': int(valid.sum()),
               'unobservable_pixels': int((~valid).sum()),
               'source_foreground_px': int((ref & valid).sum()), 'model_foreground_px': int((model & valid).sum()),
               'intersection_px': int(intersection.sum()), 'union_px': int(union.sum()),
               'source_only_px': int(missing.sum()), 'model_only_px': int(extra.sum()),
               'observable_iou': float(intersection.sum() / union.sum()) if union.any() else None,
               'visible_enclosed_projected_gap_px': int(gaps.sum()),
               'source_boundary_to_model_px': stats(rdist, rb), 'model_boundary_to_source_px': stats(mdist, mb),
               'source_only_distance_px': stats(missd, missing), 'model_only_distance_px': stats(extrad, extra),
               'regions_at_least_min_pixels': len(components), 'largest_regions': components[:12],
               'largest_by_sign': {sign: next((c for c in components if c['kind']==sign),None) for sign in ('source_only','model_only')}}
    return metrics, dict(missing=missing, extra=extra, missing_depth2d=missd, extra_depth2d=extrad,
                         ref_boundary=rb, model_boundary=mb, gaps=gaps, valid=valid)


def mask_pic(mask, valid=None):
    a = np.repeat((mask.astype(np.uint8) * 255)[..., None], 3, axis=2)
    if valid is not None:
        a[~valid] = UNKNOWN
    return Image.fromarray(a)


def heatmap(record, limit):
    a = np.full((*record['valid'].shape, 3), 28, np.uint8)
    a[~record['valid']] = UNKNOWN
    for key, distkey, color in [('missing', 'missing_depth2d', RED), ('extra', 'extra_depth2d', CYAN)]:
        sel, dist = record[key], record[distkey]
        # No target support is marked strongly, not assigned a fictitious metric.
        strength = np.nan_to_num(np.clip(dist[sel] / limit, 0, 1), nan=1.0)
        alpha = .35 + .65 * strength
        a[sel] = (28 * (1 - alpha[:, None]) + color * alpha[:, None]).astype(np.uint8)
    g = record['gaps']
    if g.any():
        a[g & ~ndi.binary_erosion(g)] = YELLOW
    return Image.fromarray(a)


def overlay(source, render, record):
    a = np.array(Image.blend(source, render, .48))
    rb, mb = record['ref_boundary'], record['model_boundary']
    a[rb] = RED
    a[mb] = CYAN
    a[rb & mb] = [255, 255, 255]
    a[~record['valid']] = (a[~record['valid']].astype(np.int16) // 2 + UNKNOWN.astype(np.int16) // 2)
    return Image.fromarray(a)


def depth_pic(path, mask, limits):
    # np.load with pickles disabled. The declared data is real rendered camera-Z,
    # never inferred from colors. Do not accept normalized [0,1] device Z implicitly.
    if path.suffix.lower() != '.npy' or path.stat().st_size > int(mask.size * 8 + 65536):
        fail(f'{path}: require bounded single .npy linear-depth raster')
    # Check the actual NPY header against the already bounded raster before
    # allocating/loading an array. Never trust a malformed claimed large shape.
    with path.open('rb') as f:
        version=np.lib.format.read_magic(f)
        if version==(1,0):header=np.lib.format.read_array_header_1_0(f)
        elif version==(2,0):header=np.lib.format.read_array_header_2_0(f)
        else:fail(f'{path}: supported NPY depth versions are 1.0 and 2.0')
        shape,order,dtype=header
        if dtype.kind!='f' or dtype.itemsize not in (4,8) or shape!=mask.shape:
            fail(f'{path}: depth must be float32/64 same shape as actual silhouette')
        header_end=f.tell();f.seek(0,2)
        if f.tell()!=header_end+mask.size*dtype.itemsize:
            fail(f'{path}: NPY depth data length mismatch')
        f.seek(0);dep=np.load(f,allow_pickle=False)
    if not isinstance(dep,np.ndarray) or dep.dtype.kind!='f' or dep.dtype.itemsize not in (4,8) or dep.shape!=mask.shape:
        fail(f'{path}: depth header and loaded array disagree')
    if not np.isfinite(dep[mask]).all() or np.any(dep[mask] <= 0) or not np.isnan(dep[~mask]).all():
        fail(f'{path}: actual foreground depth must be finite positive, background NaN; mask/depth mismatch')
    lo, hi = limits
    a = np.full((*mask.shape, 3), 24, dtype=np.uint8)
    v = dep[mask]
    t = np.clip((v - lo) / (hi - lo), 0, 1)
    # Fixed palette and fixed range, same across all views. Red=near; blue=far.
    stops = np.array([[239, 58, 40], [250, 211, 48], [57, 192, 176], [31, 83, 226]], dtype=float)
    a[mask] = np.stack([np.interp(t, np.linspace(0, 1, 4), stops[:, i]) for i in range(3)], axis=1).astype(np.uint8)
    return Image.fromarray(a), {'foreground_px': int(v.size), 'min': float(v.min()) if v.size else None,
                                'max': float(v.max()) if v.size else None,
                                'below_display_range_px': int((v < lo).sum()), 'above_display_range_px': int((v > hi).sum())}


def load_views(manifest_path):
    data = json.loads(manifest_path.read_text(encoding='utf-8'), object_pairs_hook=no_duplicate_keys, parse_constant=lambda x: fail('nonfinite JSON: '+x))
    obj(data, ['protocol','asset','registration_id','registration_note','error_limit_px','views'], ['depth','min_region_pixels','wire_asset','holdout_guard_deg'], 'manifest')
    if data['protocol'] != 'multiview-diagnostics-v1':
        fail('unknown protocol')
    nonempty(data['registration_id'], 'registration_id'); nonempty(data['registration_note'], 'registration_note')
    limit = finite_number(data['error_limit_px'], 'error_limit_px', positive=True)
    min_region = data.get('min_region_pixels', 4)
    if type(min_region) is not int or min_region <= 0:
        fail('min_region_pixels positive integer required')
    root = manifest_path.parent
    def read_path(v):
        p = (root / nonempty(v, 'path')).resolve()
        if not p.is_file():
            fail(f'missing input {p}')
        return p
    ass = obj(data['asset'], ['path','sha256'], name='asset')
    asset_path = read_path(ass['path'])
    if not isinstance(ass['sha256'], str) or not re.fullmatch('[0-9a-f]{64}', ass['sha256']) or sha(asset_path) != ass['sha256']:
        fail('declared asset SHA-256 does not match actual file')
    wire_asset = data.get('wire_asset')
    if wire_asset is not None:
        obj(wire_asset, ['path','sha256','topology'], name='wire asset')
        wire_path = read_path(wire_asset['path'])
        if (not isinstance(wire_asset['sha256'], str) or not re.fullmatch('[0-9a-f]{64}', wire_asset['sha256'])
                or sha(wire_path) != wire_asset['sha256']):
            fail('declared low control cage SHA-256 does not match actual source file')
        if wire_asset['topology'] not in ('authored-polygon-edges','authored-triangle-edges'):
            fail('wire topology must describe actual authored edges')
    guard = finite_number(data.get('holdout_guard_deg', 0), 'holdout_guard_deg')
    if not 0 <= guard <= 180: fail('holdout guard must be in [0,180] degrees')
    depth_settings = data.get('depth')
    if depth_settings is not None:
        obj(depth_settings, ['representation','units','display_limits'], name='depth settings')
        if depth_settings['representation'] != 'linear-camera-z-positive' or depth_settings['units'] not in ('m','mm','head-height'):
            fail('depth: explicit linear camera Z and m/mm/head-height units required')
        limits = depth_settings['display_limits']
        if not isinstance(limits, list) or len(limits) != 2:
            fail('depth display_limits must have two values')
        lo, hi = [finite_number(x, 'depth limit', positive=True) for x in limits]
        if lo >= hi: fail('depth display range must increase')
    views = data['views']
    if not isinstance(views, list) or not 1 <= len(views) <= MAX_VIEWS:
        fail('views must be bounded nonempty list')
    loaded=[];ids=set(); held_angles=set(); train_angles=set();train_lights=set();held_lights=set();total_pixels=0
    report = {'protocol': data['protocol'], 'manifest_sha256': sha(manifest_path), 'asset_sha256': ass['sha256'],
              'asset_bytes': asset_path.stat().st_size, 'registration_id': data['registration_id'], 'registration_note': data['registration_note'],
              'error_limit_px':limit, 'min_region_pixels':min_region, 'depth':depth_settings,
              'wire_asset':{'sha256':wire_asset['sha256'],'topology':wire_asset['topology']} if wire_asset else None,
              'holdout_guard_deg':guard,
              'scope':'Visible registered 2D masks and declared actual-render camera-Z only. Not reference depth, artistic acceptance, collision or continuous-pose certification.',
              'views':[]}
    for v in views:
        obj(v,['id','yaw_deg','split','source_kind','observation_note','camera_id','light_id','light_split','render_rgb','render_mask'],
            ['source_rgb','source_mask','valid_mask','depth_npy','depth_capture_id','wire_mask','wire_mode','wire_capture_id','camera_receipt','wire_receipt','depth_receipt'], 'view')
        ident = nonempty(v['id'],'view id')
        if not re.fullmatch('[A-Za-z0-9._-]{1,64}',ident) or ident in ids:
            fail('view id must be unique safe slug')
        ids.add(ident); yaw=finite_number(v['yaw_deg'],'yaw_deg')
        if not -180 <= yaw <= 180:
            fail('yaw_deg must be normalized within [-180,180]')
        for k in ['split','light_split']:
            if v[k] not in ('fit','heldout','regression','diagnostic'):
                fail(f'{k}: expected fit/heldout/regression/diagnostic')
        # Same approximate yaw cannot be both fitted and a geometrical held-out view.
        key = round((yaw+180)%360-180, 4)
        if v['split']=='fit': train_angles.add(key)
        if v['split']=='heldout': held_angles.add(key)
        if v['source_kind'] not in ('observed','inferred','unobserved'):
            fail('source_kind must be observed/inferred/unobserved')
        for k in ['observation_note','camera_id','light_id']: nonempty(v[k],k)
        if v['light_split']=='fit':train_lights.add(v['light_id'])
        if v['light_split']=='heldout':held_lights.add(v['light_id'])
        paths = {k:read_path(v[k]) for k in ['render_rgb','render_mask','source_rgb','source_mask','valid_mask','depth_npy','wire_mask','camera_receipt','wire_receipt','depth_receipt'] if k in v}
        model=rgb_image(paths['render_rgb']); mm=binary_image(paths['render_mask']);shape=(model.height,model.width)
        if mm.shape!=shape or not mm.any(): fail(f'{ident}: actual mask dimensions mismatch or no model foreground')
        total_pixels+=mm.size
        if total_pixels>MAX_TOTAL_PIXELS:fail('total raster pixel budget exceeded')
        vr={k:v[k] for k in ['id','yaw_deg','split','source_kind','observation_note','camera_id','light_id','light_split']}
        vr['input_sha256']={k:sha(p) for k,p in paths.items()};vr['pixels']=[model.width,model.height]
        item=dict(meta=vr, model=model, mm=mm, source=None, sm=None, valid=None, heat=None, overlay=None, depth_img=None, wire_overlay=None)
        pre={'source_rgb','source_mask','valid_mask'}
        if v['source_kind']=='unobserved':
            if pre & paths.keys(): fail(f'{ident}: unobserved view must not supply source/valid mask')
            vr['comparison']=None
        else:
            if not pre<=paths.keys(): fail(f'{ident}: source RGB, binary mask, and explicit valid mask required')
            source=rgb_image(paths['source_rgb']);sm=binary_image(paths['source_mask']);valid=binary_image(paths['valid_mask'])
            if source.size!=model.size or sm.shape!=shape or valid.shape!=shape: fail(f'{ident}: unregistered raster sizes; no implicit resize/alignment')
            met, fields=analyze(sm,mm,valid,min_region)
            vr['comparison']=met;item.update(source=source,sm=sm,valid=valid,heat=heatmap(fields,limit),overlay=overlay(source,model,fields))
        if 'wire_mask' in paths:
            if wire_asset is None:fail('wire mask requires hashed authored wire_asset')
            if v.get('wire_mode') not in ('visible','x-ray'):fail('wire_mode must be visible or explicitly x-ray')
            vr['wire_capture_id']=nonempty(v.get('wire_capture_id'),'wire_capture_id')
            wm=binary_image(paths['wire_mask'])
            if wm.shape!=shape or not wm.any():fail(f'{ident}: wire mask has wrong dimensions or no edges')
            vr['wire_mode']=v['wire_mode'];vr['wire_pixels']=int(wm.sum())
            # Exact raster from actual authored cage. No edge detection on a drawn reference.
            # Use the reference image's same registered pixel grid; mask unobserved source
            # areas but retain the actual wire pixels independently in the receipt.
            if item['source'] is not None:
                a=np.array(item['source']);wvisible=wm & item['valid'];a[~item['valid']]=(a[~item['valid']].astype(np.int16)//2+UNKNOWN.astype(np.int16)//2)
                a[wvisible]=WIRE_COLOR;vr['wire_on_observed_source_px']=int(wvisible.sum())
            else:
                a=np.array(model);a[wm]=WIRE_COLOR;vr['wire_on_observed_source_px']=None
            item['wire_overlay']=Image.fromarray(a)
        elif 'wire_mode' in v or 'wire_capture_id' in v or 'wire_receipt' in v:fail('wire metadata without actual wire mask')
        if 'depth_npy' in paths:
            if depth_settings is None: fail('depth_NPY requires shared depth settings')
            vr['depth_capture_id']=nonempty(v.get('depth_capture_id'),'depth_capture_id')
            item['depth_img'], vr['actual_depth']=depth_pic(paths['depth_npy'],mm,(lo,hi))
        elif 'depth_capture_id' in v or 'depth_receipt' in v: fail('depth metadata has no depth_npy')
        else: vr['actual_depth']=None
        if any(sha(p)!=vr['input_sha256'][k] for k,p in paths.items()):fail(f'{ident}: capture changed during diagnostics')
        loaded.append(item);report['views'].append(vr)
    if held_angles and train_angles and any(abs((a-b+180)%360-180)<=guard for a in train_angles for b in held_angles):
        fail('fitted and heldout yaw groups violate declared guard; reserve angular ranges before fitting')
    if train_lights & held_lights: fail('same light ID is both fit and heldout')
    if wire_asset and not any(x['wire_overlay'] is not None for x in loaded):fail('wire_asset provided without actual wire masks')
    if depth_settings and not any(x['depth_img'] is not None for x in loaded): fail('depth settings provided without any actual depth maps')
    return report,loaded


def _txt(draw,xy,s,size=14,fill=(37,41,48)):
    draw.text(xy,s,font=ImageFont.load_default(size=size),fill=fill)


def paste_fit(board,image,box):
    if image is None: return
    x,y,w,h=box
    im=image.copy();im.thumbnail((w,h),Image.Resampling.LANCZOS)
    board.paste(im,(x+(w-im.width)//2,y+(h-im.height)//2))


def make_board(report,items):
    # Compact matched views; original dimensions and metrics remain in JSON.
    n=len(items); cols=min(4,n);w=360;show_wire=any(it['wire_overlay'] is not None for it in items);h=1090 if show_wire else 860; margin=10;header=108
    rows=(n+cols-1)//cols
    # Limit manual inspection to two substantial projected discrepancy regions;
    # keep fit/held status prominent and never use crops to approve a whole shape.
    regions=[]
    for i,it in enumerate(items):
        c=it['meta']['comparison']
        if c:
            for region in c['largest_by_sign'].values():
                if region:regions.append((region['area_px'],i,region))
            for region in c['largest_regions'][:2]:
                if not any(j==i and r==region for _,j,r in regions):regions.append((region['area_px'],i,region))
    regions.sort(key=lambda a:(-a[0],a[1],a[2]['bbox_xyxy']))
    # Show the largest region of each sign, if both signs occur. Even if they
    # belong to one view and aggregate IoU is excellent, neither is hidden.
    chosen=[]
    for sign in ('source_only','model_only'):
        for _,i,region in regions:
            if region['kind']==sign:
                chosen.append((i,region));break
    if len(chosen)<2:
        for _,i,region in regions:
            if not any(j==i and r==region for j,r in chosen):
                chosen.append((i,region));break
    width=max(740,margin*2+cols*w)
    crop_h=185*len(chosen)
    board=Image.new('RGB',(width,header+rows*h+crop_h+25),(248,245,238));d=ImageDraw.Draw(board)
    _txt(d,(12,8),'Registered multiview diagnostics | actual asset '+report['asset_sha256'][:12],22)
    _txt(d,(12,38),'Source above actual • no fitting here • labels describe observed, inferred, or missing reference',14)
    _txt(d,(12,60),f"Red missing / cyan excess, distance intensity 0–{report['error_limit_px']:g}px; grey unobserved; yellow enclosed projected gap.",13)
    depth=report['depth'];_txt(d,(12,80),('Actual camera-Z only: near red → far blue; '+f"{depth['display_limits']} {depth['units']}" if depth else 'True depth not supplied; no reference depth inferred.'),13)
    for i,it in enumerate(items):
        x=margin+(i%cols)*w;y=header+(i//cols)*h;meta=it['meta'];cw=w-12;ph=192
        _txt(d,(x,y),f"{meta['id']} | {meta['yaw_deg']:g}° | {meta['split']} | {meta['source_kind']}",15)
        _txt(d,(x,y+19),f"Light: {meta['light_id'][:30]} ({meta['light_split']})",12)
        if it['source'] is None:_txt(d,(x+10,y+68),'No observable reference',16)
        paste_fit(board,it['source'],(x,y+34,cw,ph));paste_fit(board,it['model'],(x,y+232,cw,ph))
        _txt(d,(x,y+34),'source',12);_txt(d,(x,y+232),'actual RGB',12)
        a=mask_pic(it['sm'],it['valid']) if it['sm'] is not None else None
        b=mask_pic(it['mm'],it['valid'])
        _txt(d,(x,y+430),'binary masks: source / actual',12)
        paste_fit(board,a,(x,y+447,cw//2,105));paste_fit(board,b,(x+cw//2,y+447,cw//2,105))
        _txt(d,(x,y+558),'outline overlay / signed 2D error',12)
        paste_fit(board,it['overlay'],(x,y+575,cw//2,110));paste_fit(board,it['heat'],(x+cw//2,y+575,cw//2,110))
        _txt(d,(x,y+692),'actual linear depth (not source)',12)
        paste_fit(board,it['depth_img'],(x,y+710,cw,111))
        if it['depth_img'] is None:_txt(d,(x+12,y+750),'not captured',12)
        if show_wire:
            _txt(d,(x,y+833),f"Actual authored cage on {'reference' if it['source'] is not None else 'model'} ({meta.get('wire_mode','not captured')})",12)
            paste_fit(board,it['wire_overlay'],(x,y+852,cw,205))
        if meta['comparison']:
            met=meta['comparison'];_txt(d,(x,y+(1068 if show_wire else 839)),f"missing {met['source_only_px']} | excess {met['model_only_px']} | gap {met['visible_enclosed_projected_gap_px']}",12)
    out_crops=[]; cy=header+rows*h
    for i,region in chosen:
        it=items[i];meta=it['meta'];x0,y0,x1,y1=region['bbox_xyxy'];mw,mh=it['model'].size
        pad=max(4,int(.25*max(x1-x0,y1-y0)));box=(max(0,x0-pad),max(0,y0-pad),min(mw,x1+pad),min(mh,y1+pad))
        _txt(d,(12,cy+3),f"Inspect {meta['id']} ({meta['split']}, {meta['source_kind']}) | {region['kind']} | area {region['area_px']}px | crop {box}",15)
        step=(width-24)//3
        for j,key in enumerate(('source','model','overlay')):
            im=it[key].crop(box);crop_img=im.resize((max(1,int(im.width*min(step/im.width,151/im.height))),max(1,int(im.height*min(step/im.width,151/im.height)))),Image.Resampling.NEAREST)
            board.paste(crop_img,(12+j*step+(step-crop_img.width)//2,cy+24));_txt(d,(12+j*step,cy+166),key,12)
        out_crops.append({'view_id':meta['id'],'crop_xyxy':list(box),'region':region})
        cy+=185
    report['inspection_crops']=out_crops
    return board


def run(manifest_path, output, overwrite=False):
    manifest_path,output=Path(manifest_path).resolve(),Path(output).resolve()
    if output.exists() and not overwrite:fail('output directory already exists; pass --overwrite to replace it')
    report,items=load_views(manifest_path)
    board=make_board(report,items)
    if not output.parent.is_dir():fail('output parent must already exist')
    stage=Path(tempfile.mkdtemp(prefix='.multiview-',dir=output.parent))
    try:
        board.save(stage/'diagnostic-board.jpg',quality=91,subsampling=0)
        report['board_sha256']=sha(stage/'diagnostic-board.jpg')
        (stage/'report.json').write_text(json.dumps(report,ensure_ascii=False,allow_nan=False,indent=2)+'\n',encoding='utf-8')
        if output.exists():
            if overwrite:shutil.rmtree(output)
            else:fail('output became occupied')
        stage.rename(output)
    finally:
        if stage.exists():shutil.rmtree(stage)
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('manifest',type=Path);parser.add_argument('output',type=Path);parser.add_argument('--overwrite',action='store_true',help='Replace an existing output directory')
    args=parser.parse_args()
    try:
        result=run(args.manifest,args.output,overwrite=args.overwrite)
    except (ValueError,OSError,OverflowError) as e:
        parser.exit(2,f'diagnostics: {e}\n')
    print(f"{len(result['views'])} views, {len(result['inspection_crops'])} inspection crops; {args.output/'diagnostic-board.jpg'}")
