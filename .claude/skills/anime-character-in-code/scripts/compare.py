"""Compare a character render with its reference drawing. Works with pictures from any engine. Needs Pillow only.

  python compare.py measure REF --height 1.70 [--rows 20]
      Reads a drawing on a plain background: how wide the figure is at each height, in metres. The first table of numbers for a body or a head.
  python compare.py overlay REF RENDER out.png [--ref-marks x1,y1,x2,y2 --render-marks x1,y1,x2,y2]
      Drawing | render | both laid over each other, and how far the silhouettes agree. Dark lines that only the drawing has come out
      cyan, those that only the render has red, and where they agree it is grey. Without marks the two get the same height and are slid to where they match best. For a face give the same two landmarks in both pictures, such as crown and chin.
  python compare.py sheet out.png COLUMNS WIDTH label=picture ...
      One labelled sheet: a turntable, before and after, or five values of one number side by side.

A picture may be cut: "turnaround.png@x0,y0,x1,y1" takes one figure out of a sheet."""
import argparse, sys
from PIL import Image, ImageChops, ImageDraw, ImageFont, ImageOps, ImageStat


def load(path):
    path, _, box = path.partition("@")
    image = Image.open(path).convert("RGBA")
    flat = Image.new("RGBA", image.size, (200, 200, 200, 255))
    flat.alpha_composite(image)
    flat = flat.convert("RGB")
    return flat.crop(tuple(int(v) for v in box.split(","))) if box else flat


def mask(image, limit):
    """White where the figure is: whatever differs from the background, read from the edge of the same row (so a soft gradient is fine)."""
    w, h = image.size
    edge = image.crop((0, 0, 2, h)).resize((1, h), Image.BOX).resize((w, h))
    r, g, b = ImageChops.difference(image, edge).split()
    return ImageChops.lighter(ImageChops.lighter(r, g), b).point(lambda v: 255 if v > limit else 0)


def solid(m):
    """The mask with everything inside the figure's outline filled in: pale cloth on a pale background would leave holes."""
    w, h = m.size
    wide = Image.new("L", (w + 2, h + 2), 0)
    wide.paste(m, (1, 1))
    ImageDraw.floodfill(wide, (0, 0), 128)
    return wide.point(lambda v: 0 if v == 128 else 255).crop((1, 1, w + 1, h + 1))


def figure(image, limit):
    m = mask(image, limit)
    box = m.getbbox()
    if not box:
        sys.exit("no figure found: is the background plain? Try a lower --limit")
    return m, box


def measure(a):
    image = load(a.ref)
    m, (x0, y0, x1, y1) = figure(image, a.limit)
    scale = a.height / (y1 - y0)
    # The middle line is read at the top, where the head is, because arms and cloth hang unevenly.
    top = m.crop((0, y0, image.width, y0 + max(1, (y1 - y0) // 12))).getbbox()
    middle = (top[0] + top[2]) / 2
    print(f"figure {x0},{y0} to {x1},{y1}; {scale * 1000:.3f} mm per pixel; middle line x = {middle:.1f}")
    print("height m   left m  right m  width m   (outer edges of the whole silhouette)")
    for i in range(a.rows + 1):
        y = min(y1 - 1, round(y0 + (y1 - y0) * i / a.rows))
        row = m.crop((0, y, image.width, y + 1)).getbbox()
        if row:
            l, r = (row[0] - middle) * scale, (row[2] - middle) * scale
            print(f"{(y1 - y) * scale:8.3f} {l:8.3f} {r:8.3f} {r - l:8.3f}")


def overlay(a):
    ref, ours = load(a.ref), load(a.render)
    if a.ref_marks and a.render_marks:
        p, q = ([float(v) for v in s.split(",")] for s in (a.ref_marks, a.render_marks))
        far = lambda m: ((m[0] - m[2]) ** 2 + (m[1] - m[3]) ** 2) ** 0.5
        k, at, to = far(p) / far(q), p[:2], q[:2]
    else:
        (_, r), (_, o) = figure(ref, a.limit), figure(ours, a.limit)
        k, at, to = (r[3] - r[1]) / (o[3] - o[1]), ((r[0] + r[2]) / 2, r[3]), ((o[0] + o[2]) / 2, o[3])
    # Bring the render to the drawing's scale and place.
    x, y, edge = to[0] - at[0] / k, to[1] - at[1] / k, ours.getpixel((1, 1))
    lay = lambda dx, dy, small=1: ours.transform((ref.width // small, ref.height // small), Image.AFFINE, (small / k, 0, x + dx / k, 0, small / k, y + dy / k), Image.BICUBIC, fillcolor=edge)
    dx = dy = 0
    if not a.ref_marks:
        # Wide clothes and carried things shift a silhouette's middle, so what lies inside decides.
        small = max(1, ref.height // 400)
        less = ref.resize((ref.width // small, ref.height // small), Image.BOX)
        off = lambda i, j: sum(ImageStat.Stat(ImageChops.difference(less, lay(i, j, small))).sum)
        for step in (ref.height // 60, ref.height // 200, max(1, ref.height // 800)):
            _, dx, dy = min((off(dx + i * step, dy + j * step), dx + i * step, dy + j * step) for i in range(-4, 5) for j in (-1, 0, 1))
    laid = lay(dx, dy)
    m, n = solid(mask(ref, a.limit)), solid(mask(laid, a.limit))
    count = lambda i: i.histogram()[255]
    both, either = count(ImageChops.darker(m, n)), count(ImageChops.lighter(m, n))
    print(f"scale {k:.4f}; silhouettes agree {100 * both / max(1, either):.1f} %; only in the drawing {100 * (count(m) - both) / max(1, either):.1f} %; only in the render {100 * (count(n) - both) / max(1, either):.1f} %")
    g, h = ImageOps.grayscale(ref), ImageOps.grayscale(laid)
    out = Image.new("RGB", (ref.width * 3 + 20, ref.height), "white")
    for i, picture in enumerate((ref, laid, Image.merge("RGB", (g, h, h)))):
        out.paste(picture, (i * (ref.width + 10), 0))
    out.thumbnail((2000, 1600), Image.LANCZOS)
    out.save(a.out)
    print(a.out, out.size)


def sheet(a):
    cells = []
    for item in a.pictures:
        label, _, path = item.partition("=")
        image = load(path)
        cells.append((label, image.resize((a.width, round(image.height * a.width / image.width)), Image.LANCZOS)))
    high = max(c.height for _, c in cells) + 34
    rows = (len(cells) + a.columns - 1) // a.columns
    out = Image.new("RGB", (a.columns * (a.width + 8) + 8, rows * high + 8), (24, 26, 32))
    pen, font = ImageDraw.Draw(out), ImageFont.load_default(20)
    for i, (label, image) in enumerate(cells):
        x, y = 8 + i % a.columns * (a.width + 8), 8 + i // a.columns * high
        pen.text((x + 2, y), label, font=font, fill="white")
        out.paste(image, (x, y + 28))
    out.save(a.out)
    print(a.out, out.size)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = p.add_subparsers(required=True)
    c = s.add_parser("measure"); c.set_defaults(go=measure)
    c.add_argument("ref"); c.add_argument("--height", type=float, required=True); c.add_argument("--rows", type=int, default=20); c.add_argument("--limit", type=int, default=22)
    c = s.add_parser("overlay"); c.set_defaults(go=overlay)
    c.add_argument("ref"); c.add_argument("render"); c.add_argument("out"); c.add_argument("--ref-marks"); c.add_argument("--render-marks"); c.add_argument("--limit", type=int, default=22)
    c = s.add_parser("sheet"); c.set_defaults(go=sheet)
    c.add_argument("out"); c.add_argument("columns", type=int); c.add_argument("width", type=int); c.add_argument("pictures", nargs="+")
    a = p.parse_args()
    a.go(a)


main()
