"""Paint a closed head from four level pictures (front, 90, back, 270 degrees) without doubled eyes or dirt under the chin.

The surface is a grid of rings, crown to neck: arrays [levels, around], column 0 in front, column angle growing towards +x.
y points down, normals point outwards. A picture is (rgb, mask, slide): `slide` is what must be subtracted from the sideways
coordinate x*cos(yaw) - z*sin(yaw) to get its pixel column. Rows of the picture are heights of the head.
"""
import numpy as np
from scipy import ndimage as ndi

JOIN = 46      # degrees of the normal where the front picture hands over to the side picture
JAW = 62       # degrees around the head where the side picture starts to show the jaw line


def project(rgb, mask, slide, x, y, z, yaw):
    """Picture colour extended from usable interior pixels.

    A picture whose eight-pixel erosion leaves no support cannot provide this
    estimate. Choose a usable view instead of sampling its background.
    """
    rgb, mask = np.asarray(rgb), np.asarray(mask)
    if mask.ndim != 2 or rgb.shape != (*mask.shape, 3) or not mask.size:
        raise ValueError("project requires a nonempty RGB picture and matching 2-D mask")
    if mask.dtype.kind not in 'buif' or not np.isfinite(mask).all():
        raise ValueError("project mask must be finite")
    interior = ndi.binary_erosion(mask, iterations=8)
    if not interior.any():
        raise ValueError("project has no usable interior pixels after mask erosion")
    near = ndi.distance_transform_edt(~interior, return_distances=False, return_indices=True)
    im, t = rgb[near[0], near[1]].astype(float), np.radians(yaw)
    at = [np.clip(y, 9, len(mask) - 4), np.clip(x * np.cos(t) - z * np.sin(t) - slide, 0, mask.shape[1] - 1)]
    return np.stack([ndi.map_coordinates(im[..., k], at, order=1) for k in range(3)], -1)


def depth_inside(mask, slide, x, y):
    """Pixels between a point of the front picture and its outline."""
    d = ndi.distance_transform_edt(np.pad(mask, ((0, 40), (0, 0)), mode='edge'))
    return ndi.map_coordinates(d, [y, x - slide], order=1)


def finer(grid, times):
    """The same rings with `times` as many rows and columns; the last axis holds the values."""
    levels, around = grid.shape[:2]
    a, b = np.meshgrid(np.linspace(0, levels - 1, levels * times), np.arange(around * times) / times, indexing='ij')
    closed = np.concatenate([grid, grid[:, :1]], 1)
    return np.stack([ndi.map_coordinates(closed[..., k], [a, b], order=1) for k in range(grid.shape[2])], -1)


def spread(colour, bad):
    """Replace `bad` by the colour around it."""
    out, left, ok = colour.copy(), bad.copy(), (~bad).astype(float)
    for s in (2, 4, 8, 16, 32):
        w = ndi.gaussian_filter(ok, s, mode=('nearest', 'wrap'))
        v = np.stack([ndi.gaussian_filter(colour[..., k] * ok, s, mode=('nearest', 'wrap')) for k in range(3)], -1)
        use = left & (w > .15)
        out[use] = (v / np.maximum(w, 1e-9)[..., None])[use]
        left &= ~use
    return out


def pieces(mask):
    """Connected pieces on a grid that is closed around the head."""
    shift = mask.shape[1] // 2
    lab, n = ndi.label(np.roll(mask, shift, 1), np.ones((3, 3)))
    lab = np.roll(lab, -shift, 1)
    return [lab == i for i in range(1, n + 1)]


def drawn_marks(colour, seen):
    """Everything that is clearly not plain skin: lashes, iris, brows, mouth, ears."""
    return np.abs(colour - np.median(colour[seen], 0)).sum(-1) > 70


def eye_marks(front, side, turn, y, low):
    """(marks the front picture keeps, their second copy in the side picture)."""
    copy = np.zeros(turn.shape, bool)
    for piece in pieces(ndi.binary_dilation(drawn_marks(side, (turn > 50) & (turn < 110) & (y > .4)))):
        if np.median(turn[piece]) < 62 and .3 < y[piece].min() and y[piece].max() < low:
            copy |= piece
    keep = np.zeros(turn.shape, bool)
    for piece in pieces(drawn_marks(front, (turn < 50) & (y > .4)) & (turn < 82)):
        if np.median(turn[piece]) < 47 and y[piece].max() < low:
            keep |= piece
    return ndi.binary_dilation(keep, iterations=3), ndi.binary_dilation(copy, iterations=3)


def jaw_shade(side, normal_y, y, z, light, shade):
    """Mask of the underside: below a line from the chin to where the side picture shows the jaw shadow."""
    levels, around = y.shape
    angle = (np.arange(around) * 360 / around + 180) % 360 - 180
    down = ndi.gaussian_filter(normal_y, 1.5, mode=('nearest', 'wrap')) > .7
    runs, n = ndi.label(down[:, 0] & (y[:, 0] > .8))  # nose, lip and chin; the chin's underside reaches furthest back
    chin = max((np.flatnonzero(runs == i) for i in range(1, n + 1)), key=lambda k: np.ptp(z[k, 0]), default=[levels - 1])[0]
    under = np.zeros(y.shape, bool)

    def first(ok, lowest):
        return next((i for i in range(levels) if y[i, 0] > lowest and ok[i:i + 4].all()), levels - 1)
    for sign in (1, -1):
        columns = [int(np.argmin(np.abs(angle - sign * a))) for a in range(JAW, JAW + 8)]
        dark = ndi.median_filter(side[:, columns].mean(-1), (5, 3)) < (light.mean() + shade.mean()) / 2
        jaw = np.median([first(dark[:, k], .78) for k in range(len(columns))])
        for j in np.flatnonzero((angle * sign >= 0) & (angle * sign <= JAW)):
            under[int(round(chin + (jaw - chin) * (angle[j] / JAW) ** 2)):, j] = True
    return under, np.abs(angle) > JAW


def _smooth_line(angle, found, reach):
    """One value per column from the columns that have one, smoothed around the head by about `reach` degrees."""
    ok = np.isfinite(found)
    if ok.sum() < 4:
        return None
    order = np.argsort(angle)
    a, v = angle[order], found[order]
    ok = np.isfinite(v)
    v = np.interp(a, np.r_[a[ok] - 360, a[ok], a[ok] + 360], np.tile(v[ok], 3))
    v = ndi.gaussian_filter1d(ndi.median_filter(v, max(3, int(reach / 360 * len(a)) | 1), mode='wrap'), reach / 720 * len(a), mode='wrap')
    out = np.empty(len(v))
    out[order] = v
    return out


def bare_skull(drawn, y, light):
    """Is the back of the skull drawn in the colour of the face, and not as hair or in a tint of its own?"""
    angle = (np.arange(y.shape[1]) * 360 / y.shape[1] + 180) % 360 - 180
    return np.abs(np.median(drawn[(y > .2) & (y < .4) & (np.abs(angle) > 150)], 0) - light).sum() < 45


def neck_tones(drawn, y, under, behind, neck, chin, light, shade):
    """Two flat tones for everything below the jaw and the skull, with smooth borders read from the pictures.

    The pictures disagree where they meet, and the chin hides part of the throat, so copied pixels leave spikes and patches.
    Returns how much shade every point below the borders gets, and where that is to be used."""
    levels, around = y.shape
    angle = (np.arange(around) * 360 / around + 180) % 360 - 180
    dark = ndi.median_filter(drawn.mean(-1), 5, mode='nearest') < (light.mean() + shade.mean()) / 2
    row = np.arange(levels)[:, None]
    nape, lit = np.full(around, np.nan), np.full(around, np.nan)
    for j in range(around):
        if abs(angle[j]) > 108:  # behind the ear: where the shadow on the skull starts
            k = np.flatnonzero(dark[:, j] & (y[:, j] > .5) & (np.arange(levels) < neck[0]))
            nape[j] = y[k[0], j] if len(k) > 5 else np.nan
        seen = (np.arange(levels) >= neck[0]) & (y[:, j] < neck[1][j] / neck[2]) & ((y[:, j] > chin + .015) | (abs(angle[j]) > JAW))
        k = np.flatnonzero(seen)
        if len(k) > 5:  # where the lit neck starts again
            bright = np.flatnonzero(~dark[k, j])
            lit[j] = y[k[bright[0]], j] if len(bright) > .15 * len(k) else y[k[-1], j] + .1
    use, amount = under | ((row >= neck[0]) | (behind & under)), np.ones(y.shape)
    if not bare_skull(drawn, y, light):  # no border of a shadow to look for
        nape[:] = np.nan
    top = _smooth_line(angle, nape, 24)
    if top is not None:
        back = np.clip((np.abs(angle) - 110) / 16, 0, 1)  # the ear and the hollow behind it stay as drawn
        use = np.maximum(use, back * (y > top - .05))
        amount = np.where(back > 0, np.clip((y - top) / .004 + .5, 0, 1), amount)
    low = _smooth_line(angle, lit, 40)
    if low is not None:
        amount *= np.where(row >= neck[0] - 4, np.clip((low - y) / .004 + .5, 0, 1), 1)
    return amount, use


def paint(x, y, z, normal, height, pictures, low, one_eye=True, flat_shade=True, join=JOIN, neck=None, detail=1):
    """Colour [levels, around, 3]. `low` is the lower end of the ears as a part of the height.

    one_eye: every mark that starts in front (eye, brow, mouth) comes from the front picture only, and its second copy is
    removed from the side picture. flat_shade: the surface below the jaw, which no level picture sees, gets one flat shade
    read from the neck in the side picture. neck: (first grid row of the neck, lowest usable picture row per column, height) for a head
    that goes on below the chin; the pictures must then show those rows too. What hides behind the chin gets the shade.
    detail: the result is this many times finer than the grid, so that thin drawn lines survive; borders keep the grid.
    """
    facing = np.degrees(np.arctan2(normal[..., 0], normal[..., 2]))
    turn, h = np.abs(facing), y / height
    row = y if neck is None else np.minimum(y, neck[1])
    seen = {yaw: project(rgb, mask, slide, x, row, z, yaw) for yaw, (rgb, mask, slide) in pictures.items()}
    side = np.where((facing > 0)[..., None], seen[90], seen[270])
    front, back = 1 / (1 + np.exp((turn - join) / .8)), 1 / (1 + np.exp((140 - turn) / .8))
    clean = side
    if one_eye:
        keep, copy = eye_marks(seen[0], side, turn, h, low)
        for half in (facing > 0, facing <= 0):  # the side picture knows where the eye ends
            if (copy & half).any():
                keep &= ~(half & (turn > turn[copy & half & (turn < 75)].max()))
        clean = spread(side, copy)
        front = front * np.where(turn > 15, np.clip((depth_inside(pictures[0][1], pictures[0][2], x, row) - 9) / 5, 0, 1), 1)
        front = np.maximum(front, ndi.gaussian_filter(keep.astype(float), .7, mode=('nearest', 'wrap')))
    back = np.minimum(back, 1 - front)
    colour = seen[0] * front[..., None] + seen[180] * back[..., None] + clean * (1 - front - back)[..., None]
    drawn = colour
    cover, tone = np.zeros((*y.shape, 1)), np.zeros((*y.shape, 3))  # flat tones laid over the pictures
    if flat_shade:
        light = np.median(colour[(h > .3) & (h < .45) & (turn < 40)], 0)
        dark = seen[90][(h > .93) & (np.abs(facing - 90) < 35)]
        dark = dark[(dark.mean(-1) > .45 * light.mean()) & (dark.mean(-1) < light.mean() - 12)]
        if neck is not None and len(dark) > 30:  # more of the neck is seen now, and part of it is lit
            dark = dark[dark.mean(-1) < (light.mean() + np.percentile(dark.mean(-1), 10)) / 2]
        shade = np.median(dark, 0) if len(dark) > 30 else light  # no shadow drawn, none added
        under, behind = jaw_shade(side, normal[..., 1], h, z, light, shade)
        under |= behind & (h > low + .04) & (np.abs(colour - shade).sum(-1) > np.abs(colour - light).sum(-1)) & (turn > 60)
        under = ndi.binary_closing(np.pad(under, 6, mode='wrap'), iterations=5)[6:-6, 6:-6] | under
        w = ndi.gaussian_filter(under.astype(float), .6, mode=('nearest', 'wrap'))[..., None]
        colour = colour * (1 - w) + shade * w
        cover, tone = w, shade * w
        if neck is not None:
            chin = h[:neck[0], 0].max()
            for piece in pieces(drawn_marks(drawn, (turn < 50) & (h > .4)) & (h > chin - .08) & (turn < 60)):
                if h[piece].min() > chin - .05:  # the ink line of the chin is an outline, not a mark on the skin
                    cover = np.maximum(cover, ndi.gaussian_filter(piece.astype(float), 1.5, mode=('nearest', 'wrap'))[..., None].clip(0, .25) * 4)
                    tone = np.where(cover > 0, np.maximum(cover - w, 0) * light + w * shade, tone)
            crown = np.clip((.09 - h) / .05, 0, 1)[..., None] * bare_skull(drawn, h, light)  # four pictures meet at the crown, each with its own ink and tint
            cover, tone = np.maximum(cover, crown), np.where(crown > 0, crown * np.median(drawn[(h > .08) & (h < .14)], 0), tone)
            amount, use = neck_tones(drawn, h, under, behind, neck, chin, light, shade)
            lit = drawn[(np.arange(len(y))[:, None] >= neck[0]) & (drawn.mean(-1) > (light.mean() + shade.mean()) / 2)]
            lit = np.median(lit, 0) if len(lit) else shade  # the whole neck can lie in the shadow
            use = ndi.gaussian_filter(use.astype(float), .6, mode=('nearest', 'wrap'))[..., None]
            skin = np.where((np.arange(len(y)) >= neck[0])[:, None, None], lit, light)
            flat = shade * amount[..., None] + skin * (1 - amount[..., None])
            colour = drawn * (1 - cover) + tone
            colour, tone, cover = colour * (1 - use) + flat * use, tone * (1 - use) + flat * use, 1 - (1 - cover) * (1 - use)
        for j in np.flatnonzero(behind & (neck is None)):  # the last rows of a picture are its cut, not neck
            cut = np.flatnonzero(h[:, j] > .978)
            if len(cut) and cut[0] > 4:
                colour[cut, j] = np.median(colour[cut[0] - 4:cut[0], j], 0)
    if detail == 1:
        return colour
    x, z, row, facing, front, back = (finer(a[..., None], detail)[..., 0] for a in (x, z, row, np.sin(np.radians(facing)), front, back))
    seen = {yaw: project(rgb, mask, slide, x, row, z, yaw) for yaw, (rgb, mask, slide) in pictures.items()}
    side = np.where((facing > 0)[..., None], seen[90], seen[270])
    if one_eye:
        gone = finer(ndi.gaussian_filter(copy.astype(float), .7)[..., None], detail)
        side = side * (1 - gone) + finer(clean, detail) * gone
    colour = seen[0] * front[..., None] + seen[180] * back[..., None] + side * (1 - front - back)[..., None]
    return colour * (1 - finer(cover, detail)) + finer(tone, detail)
