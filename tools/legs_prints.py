"""Paints assets/textures/legs.png, the drawing on her trousers, boots and straps.  python tools/legs_prints.py

Points are dots of the finished sheet, 2048 wide, found by laying the drawings over the model.
  Trousers: across, the way round a leg, back to back, its front at 576 and its outside to the right; down, height from 1.015 m at 0 to 0.375 m at 1792 (`place` in models/trousers.ts).
  Boots: across the same, the front at 1600; down, from the rim to the toe (`place` in models/boots.ts).
  Below them, white on clear, the prints on belt, straps and pistol (models/belt.ts, models/pistol.ts).
Both legs and both boots share one drawing."""
import os
from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.join(os.path.dirname(__file__), "..", "reference", "pilot", "texture")
SIZE, K = 2048, 2
FONT = "C:/Windows/Fonts/bahnschrift.ttf"
INK = (15, 18, 27)


def smooth(points, steps=10):
    """A curve through all the points."""
    if len(points) < 3:
        return list(points)
    p = [points[0]] + list(points) + [points[-1]]
    out = []
    for i in range(1, len(p) - 2):
        a, b, c, d = p[i - 1], p[i], p[i + 1], p[i + 2]
        for s in range(steps):
            t = s / steps
            out.append(tuple(0.5 * (2 * b[k] + (c[k] - a[k]) * t + (2 * a[k] - 5 * b[k] + 4 * c[k] - d[k]) * t * t + (3 * b[k] - a[k] - 3 * c[k] + d[k]) * t ** 3) for k in (0, 1)))
    return out + [points[-1]]


class Cloth:
    """One piece of the sheet that goes all the way round: what leaves it on one side comes back on the other."""

    def __init__(self, image, left, across, box):
        self.image, self.left, self.across, self.box = image, left, across, box
        self.layer = image.crop(tuple(v * K for v in box))
        self.pen = ImageDraw.Draw(self.layer)

    def _each(self, points):
        for shift in (-self.across, 0, self.across):
            yield [((x + shift - self.box[0]) * K, (y - self.box[1]) * K) for x, y in points]

    def fill(self, points, colour, curved=False):
        for p in self._each(smooth(points) if curved else points):
            self.pen.polygon(p, fill=colour)

    def line(self, points, colour=INK, wide=2.4, curved=True):
        w = max(1, round(wide * K))
        for p in self._each(smooth(points) if curved else points):
            self.pen.line(p, fill=colour, width=w, joint="curve")
            for x, y in (p[0], p[-1]):
                self.pen.ellipse((x - w / 2, y - w / 2, x + w / 2, y + w / 2), fill=colour)

    def both(self, points):
        """The same on the other side of the front."""
        middle = self.left + self.across / 2
        return [(2 * middle - x, y) for x, y in points]

    def fade(self, stops):
        """Flat colour that changes slowly down the piece."""
        for y in range(self.layer.height):
            at = y / K + self.box[1]
            for (y0, a), (y1, b) in zip(stops, stops[1:]):
                if at <= y1 or y1 == stops[-1][0]:
                    t = max(0, min(1, (at - y0) / (y1 - y0)))
                    self.pen.line((0, y, self.layer.width, y), fill=tuple(round(a[k] + (b[k] - a[k]) * t) for k in range(3)))
                    break

    def done(self):
        self.image.paste(self.layer, (self.box[0] * K, self.box[1] * K))


def trousers(image):
    c = Cloth(image, 32, 1088, (0, 0, 1152, 1800))
    c.fade([(0, (54, 62, 74)), (560, (57, 66, 79)), (1060, (60, 71, 89)), (1800, (52, 61, 77))])
    front = [(925, 130), (862, 215), (780, 297), (700, 363), (648, 436), (623, 494), (608, 560), (600, 641)]
    rear = [(1020, 130), (925, 270), (780, 392), (724, 453), (683, 515), (653, 585), (600, 641), (539, 696), (510, 729), (488, 778), (445, 831), (319, 894), (230, 940), (120, 1004)]
    inset = [(483, 794), (467, 840), (442, 877), (319, 962), (230, 996), (120, 1004)]
    # The shaded inside of the thigh, up to the crease below the belly.
    c.fill(smooth([(545, 266), (492, 321), (452, 372), (421, 429), (396, 520), (384, 640), (372, 780), (340, 880)]) + [(318, 860), (300, 760), (296, 600), (296, 397), (392, 392)] + smooth([(418, 354), (450, 350), (492, 313), (545, 266)]), (35, 42, 55))
    # Two long lights down the front of the leg.
    c.fill([(597, 505), (570, 498), (562, 740), (582, 1030), (596, 740)], (72, 84, 103))
    c.fill([(664, 760), (690, 745), (692, 900), (676, 1080), (668, 900)], (71, 84, 103))
    c.fill([(664, 278), (563, 319), (640, 306)], (64, 73, 86))
    c.fill([(560, 1420), (582, 1412), (586, 1560), (572, 1790), (560, 1580)], (65, 77, 96))
    # The dark panel that sweeps from the hip to the inside of the knee.
    c.fill(smooth(front) + smooth(rear[:7])[::-1], (46, 48, 55))
    c.fill([(608, 560), (623, 494), (640, 455), (652, 500), (640, 560), (612, 612), (601, 632)], (57, 59, 67))
    c.fill(smooth(rear[7:]) + smooth(inset)[::-1], (32, 38, 51))
    c.fill([(483, 794), (470, 800), (449, 833), (443, 873), (462, 842)], (103, 118, 129))
    for path in (front, rear, inset):
        c.line(path)
    # Seams.
    c.line([(612, 90), (616, 190), (620, 314), (617, 396), (623, 494)], wide=1.7)
    c.line([(616, 330), (613, 400), (619, 478)], (82, 94, 110), 1.4)
    c.line([(545, 266), (492, 313), (450, 350), (418, 354)], (24, 29, 39), 1.8)
    c.line([(170, 262), (100, 236), (32, 205), (-60, 175)], wide=1.8)
    c.line([(1010, 1060), (1022, 1250), (1040, 1330)], (28, 34, 47), 1.7)
    # Creases in the hollow of the knee.
    dark = (36, 43, 60)
    for fold in ([(900, 1339), (951, 1310), (996, 1286), (975, 1321), (1080, 1328), (1100, 1346), (958, 1344)], [(884, 1400), (952, 1373), (914, 1365), (900, 1356), (1006, 1354), (1090, 1368), (957, 1397)], [(800, 1340), (849, 1328), (885, 1314), (840, 1357)]):
        c.fill(fold, dark)
        c.fill([(2 * 1120 - x, y + 6) for x, y in fold], dark)
    c.done()


def boots(image):
    c = Cloth(image, 1184, 832, (1168, 0, 2032, 1272))
    c.fade([(0, (51, 53, 62)), (640, (54, 57, 67)), (900, (57, 61, 71)), (1272, (59, 64, 75))])
    light, dull = (77, 82, 94), (67, 72, 84)
    strip = [(1692, 745), (1698, 868), (1715, 958), (1735, 1025), (1738, 1060), (1715, 1085), (1660, 1095), (1600, 1098)]
    counter = [(1932, 906), (1886, 868), (1880, 836), (1921, 803), (1979, 780), (2016, 774)]
    # Long lights on the shaft, and one on the instep and the toe.
    for side in (lambda p: p, c.both):
        c.fill(side([(1741, 50), (1779, 50), (1776, 300), (1756, 480), (1744, 300)]), light)
        c.fill(side([(1650, 860), (1684, 850), (1702, 960), (1722, 1030), (1708, 1050), (1672, 980)]), dull)
        c.fill(side([(1648, 1112), (1716, 1100), (1766, 1062), (1776, 1072), (1730, 1122), (1652, 1130)]), light)
        # Leather that folds over the ankle.
        for fold, colour in (
            ([(1740, 742), (1752, 712), (1790, 694), (1850, 690), (1800, 706), (1768, 724), (1756, 746), (1740, 742)], (74, 79, 92)),
            ([(1722, 812), (1762, 802), (1818, 780), (1784, 812), (1744, 824), (1722, 812)], (71, 76, 89)),
            ([(1790, 732), (1850, 716), (1940, 728), (1880, 742), (1830, 744), (1790, 732)], (40, 43, 52)),
            ([(1900, 730), (1970, 714), (2024, 706), (2024, 714), (1970, 726), (1900, 730)], (73, 77, 90)),
            ([(1930, 764), (1980, 754), (2024, 752), (2024, 761), (1980, 768), (1930, 764)], (38, 41, 50)),
        ):
            c.fill(side(fold), colour, curved=True)
        c.line(side(strip))
        c.line(side([(x - 5, y - 2) for x, y in strip[1:5]]), light, 1.6)
        c.line(side([(1738, 1044), (1780, 1032), (1826, 1014), (1870, 1006), (1930, 1003)]))
        c.line(side([(1742, 1050), (1782, 1038), (1828, 1020)]), light, 1.6)
        c.line(side([(1728, 1206), (1765, 1186), (1811, 1142), (1832, 1094), (1840, 1050), (1838, 1016)]), wide=1.9)
        c.line(side(counter))
        c.line(side([(x + 5, y + 5) for x, y in counter[2:]]), dull, 1.6)
        # A stitched line under the rim, round the corner of the flap.
        c.line(side([(1636, 330), (1637, 220), (1640, 160), (1652, 118), (1682, 92), (1730, 82), (1850, 66), (2016, 62)]), wide=1.9)
    c.line([(2016, 20), (2015, 380), (2016, 640), (2017, 770), (2016, 906)])
    c.line([(2021, 120), (2020, 400), (2021, 640)], dull, 1.5)
    c.done()


def letters(size, style):
    f = ImageFont.truetype(FONT, size)
    f.set_variation_by_name(style)
    return f


def spaced(pen, x, y, text, font, gap):
    """Writes with extra room between the letters, y being the middle of the capitals. Gives where it ends."""
    for ch in text:
        pen.text((x, y), ch, font=font, fill=(255, 255, 255, 255), anchor="lm")
        x += pen.textlength(ch, font=font) + gap
    return x - gap


def star(pen, x, y, r):
    """Our star: four points, the upright ones longer."""
    pen.polygon([(x, y - r), (x + r * 0.22, y - r * 0.22), (x + r * 0.72, y), (x + r * 0.22, y + r * 0.22), (x, y + r), (x - r * 0.22, y + r * 0.22), (x - r * 0.72, y), (x - r * 0.22, y - r * 0.22)], fill=(255, 255, 255, 255))


def prints(image):
    sheet = Image.new("RGBA", image.size, (255, 255, 255, 0))
    pen = ImageDraw.Draw(sheet)
    emblem = Image.open(os.path.join(ROOT, "emblem.png")).convert("RGBA")
    emblem = emblem.crop(emblem.getbbox())
    high = 216 * K
    emblem = emblem.resize((round(emblem.width * high / emblem.height), high), Image.LANCZOS)
    white = Image.new("RGBA", emblem.size, (255, 255, 255, 255))
    white.putalpha(emblem.getchannel("A"))
    sheet.paste(white, (40 * K, (1808 + 12) * K))
    spaced(pen, 316 * K, (1808 + 92) * K, "MERIDIAN", letters(100 * K, "Bold Condensed"), 14 * K)
    spaced(pen, 318 * K, (1808 + 186) * K, "FM-07", letters(46 * K, "SemiBold"), 5 * K)
    pen.rectangle((492 * K, (1808 + 184) * K, 660 * K, (1808 + 188) * K), fill=(255, 255, 255, 255))
    # Three marks on the strap from the belt, three round the thigh.
    small = letters(74 * K, "Bold")
    for x, y, mark in ((1184 + 96, 1344, "F"), (1184 + 288, 1344, "0"), (1184 + 480, 1344, "7"), (1184 + 150, 1456, "FM"), (1184 + 450, 1456, "07")):
        pen.text((x * K, y * K), mark, font=small, fill=(255, 255, 255, 255), anchor="mm")
    star(pen, 1872 * K, 1456 * K, 44 * K)
    spaced(pen, 1196 * K, 1636 * K, "FM-07", letters(72 * K, "Bold"), 34 * K)
    return sheet


def main():
    solid = Image.new("RGB", (SIZE * K, SIZE * K), (54, 62, 76))
    trousers(solid)
    boots(solid)
    marks = prints(solid)
    out = solid.convert("RGBA")
    # Clear, but for the marks, wherever neither trousers nor boots lie.
    for box in ((1152, 0, 1168, SIZE), (2032, 0, SIZE, SIZE), (1152, 1272, SIZE, SIZE), (0, 1800, SIZE, SIZE)):
        b = tuple(v * K for v in box)
        out.paste(marks.crop(b), b[:2])
    out = out.resize((SIZE, SIZE), Image.LANCZOS)
    out.save(os.path.join(ROOT, "legs.png"), optimize=True)


main()
