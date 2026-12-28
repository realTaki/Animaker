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


def paint(x, y, z, normal, height, pictures, low, one_eye=True, flat_shade=True, join=JOIN):
    """Colour [levels, around, 3]. `low` is the lower end of the ears as a part of the height.

    one_eye: every mark that starts in front (eye, brow, mouth) comes from the front picture only, and its second copy is
    removed from the side picture. flat_shade: the surface below the jaw, which no level picture sees, gets one flat shade
    read from the neck in the side picture.
    """
    facing = np.degrees(np.arctan2(normal[..., 0], normal[..., 2]))
    turn, h = np.abs(facing), y / height
    seen = {yaw: project(rgb, mask, slide, x, y, z, yaw) for yaw, (rgb, mask, slide) in pictures.items()}
    side = np.where((facing > 0)[..., None], seen[90], seen[270])
    front, back = 1 / (1 + np.exp((turn - join) / .8)), 1 / (1 + np.exp((140 - turn) / .8))
    clean = side
    if one_eye:
        keep, copy = eye_marks(seen[0], side, turn, h, low)
        for half in (facing > 0, facing <= 0):  # the side picture knows where the eye ends
            if (copy & half).any():
                keep &= ~(half & (turn > turn[copy & half & (turn < 75)].max()))
        clean = spread(side, copy)
        front = front * np.where(turn > 15, np.clip((depth_inside(pictures[0][1], pictures[0][2], x, y) - 9) / 5, 0, 1), 1)
        front = np.maximum(front, ndi.gaussian_filter(keep.astype(float), .7, mode=('nearest', 'wrap')))
    back = np.minimum(back, 1 - front)
    colour = seen[0] * front[..., None] + seen[180] * back[..., None] + clean * (1 - front - back)[..., None]
    if flat_shade:
        light = np.median(colour[(h > .3) & (h < .45) & (turn < 40)], 0)
        neck = seen[90][(h > .93) & (np.abs(facing - 90) < 35)]
        neck = neck[(neck.mean(-1) > .45 * light.mean()) & (neck.mean(-1) < light.mean() - 12)]
        shade = np.median(neck, 0) if len(neck) > 30 else light  # no shadow drawn, none added
        under, behind = jaw_shade(side, normal[..., 1], h, z, light, shade)
        under |= behind & (h > low + .04) & (np.abs(colour - shade).sum(-1) > np.abs(colour - light).sum(-1)) & (turn > 60)
        under = ndi.binary_closing(np.pad(under, 6, mode='wrap'), iterations=5)[6:-6, 6:-6] | under
        w = ndi.gaussian_filter(under.astype(float), .6, mode=('nearest', 'wrap'))[..., None]
        colour = colour * (1 - w) + shade * w
        for j in np.flatnonzero(behind):  # the last rows of a picture are its cut, not neck
            cut = np.flatnonzero(h[:, j] > .978)
            if len(cut) and cut[0] > 4:
                colour[cut, j] = np.median(colour[cut[0] - 4:cut[0], j], 0)
    return colour
