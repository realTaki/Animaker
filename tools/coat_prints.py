"""Paints the sheet her coat is drawn from.  python tools/coat_prints.py  ->  assets/textures/coat.png

The sheet holds three soft fields instead of a picture (src/player/paint/coat.ts cuts them at one half, so edges stay sharp from near):
red where a fold is drawn in shade, green how deep that shade is, blue the seams and, on the black armband, the white print.
Folds are given in millimetres as they are measured on the front, side and back drawings, then carried over to the unrolled cloth with the coat's own measures,
which are read from models/coat.ts, narrower and shorter as that one is. Change the cut of the coat there, run this again, and the folds stay where they were drawn."""
import ast, math, os, re
from PIL import Image, ImageChops, ImageDraw, ImageFilter

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
SOURCE = open(os.path.join(ROOT, "reference", "pilot", "cloth", "coat.ts"), encoding="utf8").read()
def read(name):
    return ast.literal_eval(re.search(r"const %s = (\[.*?\]);" % name, SOURCE, re.S).group(1))
def box(name):
    return ast.literal_eval(re.search(r"\b%s = (\[[^\]]*\])" % name, SOURCE).group(1))
LEFT, RIGHT, SLIM, SLEEVE = read("LEFT"), read("RIGHT"), read("SLIM"), read("SLEEVE")
BODY, COLLAR, ARM_L, ARM_R, INSIDE, TAPE, STITCH, ARMBAND = (box(n) for n in ("BODY", "COLLAR", "LEFT_SLEEVE", "RIGHT_SLEEVE", "INSIDE", "TAPE", "STITCH", "ARMBAND"))
LOW, HIGH, LONG = 0.18, 1.34, 0.48
SIZE, FINE = 2048, 2          # drawn twice as large, then made smaller

shade = Image.new("L", (SIZE * FINE, SIZE * FINE), 0)
depth = Image.new("L", (SIZE * FINE, SIZE * FINE), 0)
lines = Image.new("L", (SIZE * FINE, SIZE * FINE), 0)

# ---------- the coat's measures ----------
def table(rows, x, c):
    if x <= rows[0][0]: return rows[0][c]
    if x >= rows[-1][0]: return rows[-1][c]
    i = next(k for k in range(len(rows) - 1) if x <= rows[k + 1][0])
    def slope(k):
        a, b = max(0, k - 1), min(len(rows) - 1, k + 1)
        return (rows[b][c] - rows[a][c]) / max(1e-9, rows[b][0] - rows[a][0])
    h = rows[i + 1][0] - rows[i][0]; t = (x - rows[i][0]) / h; t2, t3 = t * t, t * t * t
    return rows[i][c] * (2 * t3 - 3 * t2 + 1) + slope(i) * h * (t3 - 2 * t2 + t) + rows[i + 1][c] * (3 * t2 - 2 * t3) + slope(i + 1) * h * (t3 - t2)
def curve(p, t):
    x = min(0.999999, max(0, t)) * (len(p) - 1); i = int(x); f = x - i; q = lambda k: p[max(0, min(len(p) - 1, k))]
    w = (-0.5 * f ** 3 + f * f - 0.5 * f, 1.5 * f ** 3 - 2.5 * f * f + 1, -1.5 * f ** 3 + 2 * f * f + 0.5 * f, 0.5 * f ** 3 - 0.5 * f * f)
    return tuple(sum(w[k] * q(i - 1 + k)[d] for k in range(4)) for d in range(2))
cuts = {}
def cut(side, y, drawn=False):
    """One half of the sheet at a height, from the front edge to the middle of the back: points, how far along the cloth each lies in metres, and how far along the cloth it stands out most to the side.
    `drawn` leaves it as wide as in the drawings."""
    key = (side, round(y, 4), drawn)
    if key not in cuts:
        rows = LEFT if side > 0 else RIGHT; c = [table(rows, y, k) * (1 if drawn or k == 0 else table(SLIM, y, 1)) for k in range(10)]
        bx, bz = c[7] * 0.525, c[8] + (c[9] - c[8]) * 0.80
        p = [curve([(c[1], c[2]), (c[3], c[4]), (c[5], c[6]), (c[7], c[8]), (bx, bz), (0, c[9]), (-bx, bz)], i / 120 * 5 / 6) for i in range(121)]
        far = [0]
        for a, b in zip(p, p[1:]): far.append(far[-1] + math.dist(a, b))
        out = max(q[0] for q in p); widest = [i for i in range(24, 90) if p[i][0] > out - 0.0015]
        cuts[key] = (p, far, sum(widest) // len(widest), sum(far[i] for i in widest) / len(widest))
    return cuts[key]
# The skirt is cut shorter than it is drawn. This much of its drawn length is left behind, in front and at the sides, and it starts below the belt.
SHORT, BELT = {"back": 0.873, "front": 0.966, "side": 0.920}, 0.980
def on_body(view, x, y, turn=0.0, side=1):
    """Millimetres in a drawing to (u, height). Right in the front view is her left, in the back view her right; the side view shows her left, its right is behind her; with `side` -1 it is taken for her right.
    `turn` keeps that many metres clear of the place where the coat turns out of sight: the light sees to it that it is dark there."""
    x, y = x / 1000, y / 1000
    if view != "side": side = 1 if (x >= 0) == (view == "front") else -1
    was = max(q[0] for q in cut(side, max(LOW, min(1.30, y)), True)[0]); y = y if y > BELT else BELT - (BELT - y) * SHORT[view]
    p, far, w, wide = cut(side, max(LOW, min(1.30, y))); x *= max(q[0] for q in p) / was
    way = (lambda i: -p[i][1]) if view == "side" else (lambda i: p[i][0])
    lo, hi = (0, len(p) - 1) if view == "side" else (0, w) if view == "front" else (w, len(p) - 1)
    want = x if view == "side" else abs(x); up = way(hi) > way(lo); d = far[lo] if (want < way(lo)) == up else far[hi]
    for i in range(lo, hi):
        a, b = way(i), way(i + 1)
        if min(a, b) <= want <= max(a, b) and a != b: d = far[i] + (far[i + 1] - far[i]) * (want - a) / (b - a); break
    if view == "front": d = min(d, wide - turn)
    if view == "back": d = max(d, wide + turn)
    t = d / far[-1] / 2
    return (t if side > 0 else 1 - t, y)
def on_arm(side, view, x, y):
    """Millimetres in a drawing to (degrees round the arm, metres down it)."""
    x, y = x / 1000, y / 1000
    dx, dy = math.cos(math.radians(76)), math.sin(math.radians(76))
    if view == "side":
        d = (1.348 - y) / dy - 0.012; z = -0.038 - 0.017 * min(d, 0.24) + max(0, d - 0.24) * 0.135; o = -x - z
        c = max(-1, min(1, o / table(SLEEVE, d, 3 if o > 0 else 4))); return (math.degrees(math.acos(c)), d)
    x = abs(x); d = (x - 0.128) * dx + (1.348 - y) * dy; o = (x - 0.128) * dy - (1.348 - y) * dx
    s = max(-1, min(1, o / table(SLEEVE, d, 1 if o > 0 else 2))); a = math.degrees(math.asin(s))
    if view == "back": a = 180 - a        # from 90 on her outer side over 180 to 270
    return (a, d)

# ---------- drawing on the sheet ----------
def spot(b, u, v): return ((b[0] + u * b[2]) * FINE, (b[1] + v * b[3]) * FINE)
def body(b=BODY): return lambda q: spot(b, q[0], (HIGH - q[1]) / (HIGH - LOW))
def arm(b): return lambda q: spot(b, q[0] / 360 + 0.5, q[1] / LONG)
def flat(b): return lambda q: spot(b, q[0], q[1])
def dense(points, closed, step=6.0):
    out = []
    pairs = list(zip(points, points[1:] + points[:1])) if closed else list(zip(points, points[1:]))
    for a, b in pairs:
        n = max(1, int(math.dist(a, b) / step)); out += [(a[0] + (b[0] - a[0]) * i / n, a[1] + (b[1] - a[1]) * i / n) for i in range(n)]
    return out if closed else out + [points[-1]]
def curved(points, closed=False, steps=6):
    n = len(points); out = []
    for i in range(n if closed else n - 1):
        q = [points[(i + k) % n] if closed else points[max(0, min(n - 1, i + k))] for k in (-1, 0, 1, 2)]
        for s in range(steps):
            f = s / steps; w = (-0.5 * f ** 3 + f * f - 0.5 * f, 1.5 * f ** 3 - 2.5 * f * f + 1, -1.5 * f ** 3 + 2 * f * f + 0.5 * f, 0.5 * f ** 3 - 0.5 * f * f)
            out.append(tuple(sum(w[k] * q[k][d] for k in range(4)) for d in range(2)))
    return out if closed else out + [points[-1]]
def fill(points, deep, limit):
    """A patch of shade, `deep` 0 to 1, kept inside its part of the sheet. Where patches meet the deeper one stays."""
    x0, y0, x1, y1 = (int(v * FINE) for v in (limit[0], limit[1], limit[0] + limit[2], limit[1] + limit[3]))
    x0, y0 = max(x0, int(min(p[0] for p in points)) - 8), max(y0, int(min(p[1] for p in points)) - 8)
    x1, y1 = min(x1, int(max(p[0] for p in points)) + 8), min(y1, int(max(p[1] for p in points)) + 8)
    if x1 <= x0 or y1 <= y0: return
    layer = Image.new("L", (x1 - x0, y1 - y0), 0); ImageDraw.Draw(layer).polygon([(x - x0, y - y0) for x, y in points], fill=255)
    shade.paste(255, (x0, y0), layer)
    # The depth reaches a little past the patch, so that its edge does not fade.
    old = depth.crop((x0, y0, x1, y1)); value = Image.new("L", old.size, int(40 + 215 * deep))
    depth.paste(ImageChops.lighter(old, value), (x0, y0), layer.filter(ImageFilter.MaxFilter(9)))
def line(points, wide=1.0, taper=False, into=lines):
    """A line with soft sides. `wide` 1 is a seam; with `taper` it runs out to nothing at both ends."""
    draw = ImageDraw.Draw(into); n = len(points) - 1; r = 9
    for k in range(r, 0, -1):
        for i in range(n):
            t = (i + 0.5) / n; top = wide * (min(1, 3.0 * min(t, 1 - t) + 0.25) if taper else 1)
            value = int(255 * max(0, min(1, 0.5 + 0.5 * top - 0.14 * (k - 1) * 0.9)))
            if value > 0: draw.line([points[i], points[i + 1]], fill=value, width=2 * k - 1)

def fold(view, points, deep=0.5, turn=0.0, side=1):
    fill([body()(on_body(view, x, y, turn, side)) for x, y in dense(points, True)], deep, BODY)
def stroke(view, points, wide=0.9, side=1):
    line([body()(on_body(view, x, y, 0.0, side)) for x, y in dense(curved(points), False)], wide, True)
def crease(side, view, points, deep=0.6):
    b = ARM_L if side > 0 else ARM_R; q = [on_arm(side, view, x, y) for x, y in dense(points, True, 3.0)]
    # The picture of a sleeve is cut open along its back: what crosses the cut is drawn at both ends.
    for turn in (0, -360): fill([arm(b)((a + turn, d)) for a, d in q], deep, b)
def pinch(side, view, points, wide=0.8):
    b = ARM_L if side > 0 else ARM_R; q = [on_arm(side, view, x, y) for x, y in dense(curved(points), False, 3.0)]
    for turn in (0, -360):
        inside = [(a + turn, d) for a, d in q if -178 < a + turn < 178]
        if len(inside) > 2: line([arm(b)(r) for r in inside], wide, True)

# ---------- the body: folds ----------
# Back: the long V in the middle, the folds that start under the belt, the two that open at the hem, and the turned sides.
fold("back", [(-142, 958), (-122, 966), (-119, 900), (-111, 805), (-124, 880)], 0.8)
fold("back", [(-112, 812), (-86, 730), (-60, 660), (-33, 598), (0, 637), (40, 690), (75, 757), (101, 836), (91, 765), (74, 685), (54, 604), (39, 548), (20, 510), (-2, 488), (-13, 440), (-5, 362), (-26, 410), (-49, 480), (-70, 556), (-86, 625), (-101, 700)], 0.10)
fold("back", [(104, 976), (129, 964), (118, 915), (103, 872), (108, 925)], 0.7)
fold("back", [(-190, 990), (-142, 958), (-158, 905), (-178, 850), (-192, 770), (-199, 690), (-213, 542), (-214, 692), (-240, 600), (-300, 600), (-300, 990)], 0.9, 0.030)
fold("back", [(190, 990), (131, 962), (155, 900), (172, 840), (182, 780), (188, 710), (196, 652), (213, 625), (225, 520), (240, 420), (249, 250), (320, 250), (320, 990)], 0.9, 0.050)
fold("back", [(-164, 615), (-186, 530), (-203, 470), (-228, 360), (-244, 250), (-153, 250), (-163, 380), (-168, 500)], 0.6)
fold("back", [(151, 622), (152, 500), (146, 380), (135, 250), (217, 250), (196, 420), (175, 525)], 0.6)
fold("back", [(-96, 990), (-62, 990), (-46, 955), (-32, 928), (-56, 942), (-80, 962)], 0.5)
fold("back", [(60, 990), (96, 990), (90, 966), (62, 944), (8, 921), (42, 952)], 0.5)
stroke("back", [(100, 830), (91, 767), (74, 686), (54, 606)])
# Above the belt the loose cloth folds over it.
fold("back", [(-200, 990), (-126, 1012), (-112, 1062), (-118, 1110), (-138, 1150), (-200, 1150)], 0.8)
fold("back", [(200, 990), (128, 1012), (108, 1060), (116, 1105), (140, 1150), (200, 1150)], 0.8)
fold("back", [(-84, 1024), (-58, 1030), (-72, 1052), (-98, 1072)], 0.3)
fold("back", [(84, 1024), (56, 1030), (76, 1056), (102, 1070)], 0.3)
# Her sides, as the side view shows the left one: a thin fold that falls from the elbow.
for m in (1, -1):
    fold("side", [(92, 822), (128, 745), (150, 672), (163, 616), (134, 684), (112, 752)], 0.7, side=m)
    stroke("side", [(94, 818), (124, 732), (160, 624)], 0.8, side=m)
# The front panels, from the front.
fold("front", [(-172, 900), (-186, 810), (-199, 700), (-208, 543), (-218, 657), (-236, 520), (-249, 400), (-258, 220), (-320, 220), (-320, 900)], 0.9, 0.040)
for m, low in ((-1, [(-180, 868), (-200, 836), (-260, 836)]), (1, [(180, 868), (200, 836), (260, 836)])):
    fold("front", [(m * 150, 1190), (m * 131, 1150), (m * 136, 1100), (m * 141, 1045), (m * 152, 980), (m * 161, 930)] + low + [(m * 260, 1190)], 0.8, -0.006)
# Under the collar and under the belt.
def level(points, deep): fill([body()(q) for q in points], deep, BODY)
level([(0.2, 1.34), (0.8, 1.34)] + curved([(0.80, 1.222), (0.71, 1.226), (0.655, 1.208), (0.60, 1.219), (0.52, 1.204), (0.42, 1.217), (0.36, 1.206), (0.29, 1.226), (0.20, 1.222)]), 0.9)
MIDDLE = lambda d: 1.011 + (0.976 - 1.011) * (abs(d) / 0.181) ** 1.7
under = [-0.166 + 0.350 * i / 60 for i in range(61)]
def beside(d, y): return (max(0.004, 0.5 + d / cut(1, y)[1][-1] / 2) if d <= 0 else 0.5 + d / cut(-1, y)[1][-1] / 2, y)
level([beside(d, MIDDLE(d)) for d in under] + [beside(d, MIDDLE(d) - 0.0315 - 0.0030 * math.sin(d * 41 + 12.1)) for d in reversed(under)], 0.8)

# ---------- the body: seams ----------
def long_seam(side, metres, top, low):
    pts = []
    for i in range(121):
        y = low + (top - low) * i / 120; far = cut(side, y)[1]; t = metres / far[-1] / 2; pts.append(body()((t if side > 0 else 1 - t, y)))
    line(pts, 1.5)
for m in (1, -1): long_seam(m, 0.028, 1.20, 0.19)
line([body()((0.5, y)) for y in (0.988, 0.19)], 1.4)

# ---------- the lining ----------
def lining(points): fill([body(INSIDE)(on_body("back", -x, y)) for x, y in dense(points, True)], 0.5, INSIDE)
lining([(-150, 700), (-172, 250), (-240, 250), (-215, 560), (-180, 800)])
lining([(-72, 800), (-106, 250), (-58, 250)])
lining([(160, 640), (146, 250), (92, 250), (120, 520)])
lining([(210, 620), (196, 250), (270, 250), (240, 480)])
lining([(28, 600), (12, 250), (48, 250)])

# ---------- the sleeves ----------
def ring(b, points, deep): fill([arm(b)(q) for q in points], deep, b)
UNDER = [(-180, 0.093), (-150, 0.100), (-120, 0.130), (-90, 0.165), (-60, 0.163), (-30, 0.158), (0, 0.150), (30, 0.139), (60, 0.124), (90, 0.109), (120, 0.099), (150, 0.093), (180, 0.093)]
for b in (ARM_L, ARM_R): ring(b, [(-180, 0), (180, 0)] + UNDER[::-1], 0.9)
# Right, front: the star of folds at her elbow. An almond with its own line lies in the bend.
crease(-1, "front", [(-188, 1173), (-168, 1180), (-146, 1190), (-140, 1090), (-156, 1103)], 0.7)
crease(-1, "front", [(-219, 1104), (-208, 1114), (-190, 1118), (-173, 1108), (-158, 1096), (-188, 1097)], 0.8)
pinch(-1, "front", [(-219, 1104), (-206, 1115), (-189, 1118), (-172, 1107)]); pinch(-1, "front", [(-217, 1101), (-190, 1096), (-158, 1096)])
crease(-1, "front", [(-197, 1062), (-178, 1068), (-150, 1086), (-140, 1000), (-150, 925), (-200, 925), (-203, 962), (-181, 1008), (-182, 1040)], 0.8)
crease(-1, "front", [(-231, 1046), (-221, 1028), (-212, 1003), (-203, 948), (-217, 985)], 0.3)
crease(-1, "front", [(-207, 1160), (-199, 1150), (-196, 1130), (-203, 1140)], 0.3)
# Right, back.
crease(-1, "back", [(150, 1130), (159, 1090), (188, 1052), (208, 1073), (205, 1015), (213, 978), (190, 1002), (196, 960), (214, 900), (150, 900)], 0.8)
crease(-1, "back", [(209, 1129), (228, 1098), (238, 1062), (247, 1028), (232, 1050)], 0.6)
crease(-1, "back", [(176, 1216), (161, 1170), (166, 1150), (172, 1180)], 0.4)
pinch(-1, "back", [(148, 1072), (160, 1050), (176, 1022)]); pinch(-1, "back", [(178, 1212), (166, 1175), (164, 1150)], 0.7)
# Left, front and side.
ring(ARM_L, [(-180, 0.20), (180, 0.20)] + [(a, 0.2405 + 0.003 * math.sin(a * 0.05) + 0.002 * math.sin(a * 0.13)) for a in range(180, -181, -12)], 0.9)
crease(1, "front", [(150, 1112), (196, 1116), (170, 1088), (210, 1090), (172, 1057), (188, 1028), (213, 998), (204, 962), (205, 920), (150, 920)], 0.8)
pinch(1, "front", [(170, 1088), (189, 1093), (212, 1091)]); pinch(1, "front", [(172, 1057), (180, 1042), (190, 1026)], 0.7)
crease(1, "front", [(242, 981), (216, 951), (230, 942), (262, 945)], 0.4)
crease(1, "side", [(98, 990), (76, 966), (50, 940), (74, 948), (78, 915), (125, 915), (125, 1040), (108, 1046)], 0.8)
crease(1, "side", [(14, 1105), (36, 1102), (62, 1106), (38, 1090), (18, 1072)], 0.5)
crease(1, "side", [(8, 1052), (22, 1034), (36, 1010), (20, 1000), (0, 985)], 0.5)
pinch(1, "side", [(28, 1078), (42, 1093), (60, 1106)], 0.7)
# Left, back.
crease(1, "back", [(-140, 1112), (-166, 1108), (-168, 1081), (-200, 1066), (-172, 1048), (-208, 1000), (-186, 1010), (-205, 950), (-214, 900), (-150, 900)], 0.8)
crease(1, "back", [(-245, 996), (-236, 948), (-252, 948)], 0.4)
pinch(1, "back", [(-148, 1072), (-160, 1050), (-172, 1028)])

# ---------- the collar: along it from 0 to 1, and across it from the outer edge (0) to the fold (0.6) ----------
def on_collar(q): return spot(COLLAR, q[0], 1 - q[1])
for v in (0.190, 0.216): line([on_collar((0.02 + 0.96 * i / 200, v)) for i in range(201)], 0.45 if v > 0.2 else 0.7)
A, B, C, D = read("TAB_AT")
line([on_collar((A + (B - A) * x, C + (D - C) * y)) for x, y in ((0.05, 0), (0.95, 0), (1, 0.12), (1, 0.88), (0.95, 1), (0.05, 1), (0, 0.88), (0, 0.12), (0.05, 0))], 1.6)
line([on_collar((A + (B - A) * x, (C + D) / 2)) for x in (0.24, 0.5, 0.76)], 0.8)
for m in (0, 1):
    side = (lambda t: t / 2) if m == 0 else (lambda t: 1 - t / 2)
    def patch(points, deep): fill([on_collar((side(t), v)) for t, v in points], deep, COLLAR)
    patch([(0.700, 0.56), (0.800, 0.56), (0.786, 0.16), (0.762, 0.40)], 0.6)
    patch([(0.548, 0.58), (0.600, 0.50), (0.532, 0.30)], 0.4)
    patch([(0.05, 0.18), (0.18, 0.12), (0.33, 0.06), (0.42, 0.0), (0.05, 0.0)], 0.3)
    patch([(0.0, 0.66), (0.10, 0.62), (0.22, 0.44), (0.16, 0.42), (0.0, 0.40)], 0.4)
    line([on_collar((side(0.603 - 0.008 * i / 20), 0.50 * i / 20)) for i in range(21)], 0.9)

# ---------- straps, belt and cuffs: a seam along both edges ----------
for v in (0.14, 0.86): line([spot(STITCH, 0, v), spot(STITCH, 1, v)], 0.5)

# The zip's teeth, in groups with a gap between them.
for i in range(100):
    if i % 7 < 5: fill([spot(TAPE, (i + f) / 100, v) for f, v in ((0.15, 0.22), (0.62, 0.22), (0.62, 0.78), (0.15, 0.78))], 0.3, TAPE)

# ---------- the armband: the ship's own mark ----------
def on_band(a, v): return spot(ARMBAND, a / 360 + 0.5, v)
AROUND, TALL = 0.345, 0.090       # metres round the band and from edge to edge
def band(x, y, middle=116): return on_band(middle + x / 1000 / AROUND * 360, 0.5 - y / 1000 / TALL)
mark = Image.open(os.path.join(ROOT, "reference", "pilot", "texture", "emblem.png")).convert("RGBA").split()[3]
w, h = (round(abs(band(27, 0)[0] - band(-27, 0)[0])), round(abs(band(0, 27)[1] - band(0, -27)[1]))); at = band(-27, 40)
lines.paste(ImageChops.lighter(lines.crop((round(at[0]), round(at[1]), round(at[0]) + w, round(at[1]) + h)), mark.resize((w, h), Image.LANCZOS)), (round(at[0]), round(at[1])))
# MERIDIAN in strokes of one width, some of them cut short.
LETTERS = {"M": [[(0, 0), (0, 1), (0.5, 0.42), (1, 1), (1, 0)]], "E": [[(1, 1), (0, 1), (0, 0), (1, 0)], [(0.22, 0.5), (0.86, 0.5)]], "R": [[(0, 0), (0, 1), (1, 1), (1, 0.5), (0.22, 0.5)], [(0.5, 0.5), (1, 0)]],
    "I": [[(0, 0), (0, 1)]], "D": [[(0, 0), (0, 1), (0.62, 1), (1, 0.68), (1, 0.32), (0.62, 0), (0.22, 0)]], "A": [[(0, 0), (0.5, 1), (1, 0)], [(0.36, 0.3), (0.64, 0.3)]], "N": [[(0, 0), (0, 1), (1, 0), (1, 1)]]}
draw = ImageDraw.Draw(lines); word = "MERIDIAN"; wide = {"I": 0.0}; gap, width, tall, x = 4.2, 5.4, 9.5, 0.0
total = sum(wide.get(c, 1) * width for c in word) + gap * (len(word) - 1)
for c in word:
    for path in LETTERS[c]:
        pts = [band(x - total / 2 + px * wide.get(c, 1) * width, -31 + py * tall) for px, py in path]
        draw.line(pts, fill=255, width=9, joint="curve")
        for p in pts: draw.ellipse([p[0] - 4, p[1] - 4, p[0] + 4, p[1] + 4], fill=255)
    x += wide.get(c, 1) * width + gap
# Two white lines cross at its front. Folds of the black cloth.
for a, b in (((38, 0.0), (-16, 1.0)), ((-22, 0.34), (38, 1.0))): draw.line([on_band(*a), on_band(*b)], fill=255, width=40)
for pts in ([(150, 0.02), (178, 0.55), (168, 0.98), (158, 0.62), (146, 0.98), (154, 0.5)], [(-20, 0.0), (6, 0.5), (-12, 1.0), (-70, 1.0), (-60, 0.0)], [(78, 0.0), (88, 0.0), (70, 0.60)]): fill([on_band(*p) for p in pts], 0.5, ARMBAND)

# ---------- together ----------
def small(im, blur): return im.filter(ImageFilter.GaussianBlur(blur)).resize((SIZE, SIZE), Image.BOX)
# The game reads the sheet as colours, so the numbers are written the way colours are.
def coded(im): return im.point([round(255 * ((v / 255) * 12.92 if v / 255 <= 0.0031308 else 1.055 * (v / 255) ** (1 / 2.4) - 0.055)) for v in range(256)])
out = Image.merge("RGB", [coded(small(shade, 1.6)), coded(small(depth, 1.0)), coded(small(lines, 1.0))])
path = os.path.join(ROOT, "reference", "pilot", "texture", "coat.png"); out.save(path, optimize=True); print(path, out.size, os.path.getsize(path) // 1024, "KB")
