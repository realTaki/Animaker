"""Look at GLB files from many sides at once, drawn by Three.js in headless Chrome and not by our own point renderer.

    from glb_tiles import render
    render({'Pilot': 'pilot.glb'}, [{'glb': 'Pilot', 'yaw': 45, 'pitch': -30, 'look': 'clay'}], columns=1)  -> PIL image

Each tile: glb, yaw, pitch (positive looks down), at (point looked at), half (half width shown), look ('paint', 'clay', 'wire',
or 'parts': eyes red, mouth green, head blue, to count what can be seen), morphs ({shape key: weight}).
Needs `npm ci` once and Chrome or Chromium.
"""
import base64
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def render(files, tiles, columns=4, size=400):
    glbs = {name: base64.b64encode(Path(path).read_bytes()).decode() for name, path in files.items()}
    rows = -(-len(tiles) // columns)
    if size * max(columns, rows) > 8192:
        raise ValueError('the picture would be larger than 8192 pixels, which the browser silently shrinks')
    chrome = next(filter(None, map(shutil.which, ('google-chrome', 'chromium', 'chromium-browser'))))
    # Chromium from snap may only read and write ordinary folders below the home directory
    with tempfile.TemporaryDirectory(dir=Path.home()) as d:
        page, picture = Path(d) / 'tiles.html', Path(d) / 'tiles.png'
        subprocess.run([ROOT / 'node_modules/.bin/esbuild', HERE / 'glb_tiles.js', '--bundle', '--minify', f'--outfile={d}/tiles.js', '--log-level=error'], check=True, cwd=ROOT)
        # without createImageBitmap textures load as <img>, which the virtual clock of headless Chrome waits for
        head = f'window.createImageBitmap=undefined;window.GLBS={json.dumps(glbs)};window.TILES={json.dumps(tiles)};window.TILE_SIZE={size};window.COLUMNS={columns}'
        page.write_text(f'<body><script>{head}</script><script src="tiles.js"></script>')
        done = subprocess.run([chrome, '--headless=new', '--no-sandbox', '--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--hide-scrollbars',
                               '--enable-logging=stderr', f'--window-size={size * columns},{size * rows + 100}', '--virtual-time-budget=9000', f'--screenshot={picture}', page.as_uri()],
                              capture_output=True, text=True, timeout=180)
        wrong = [line for line in done.stderr.splitlines() if 'TILES FAILED' in line or 'Uncaught' in line]
        if wrong or not picture.exists():
            raise RuntimeError(wrong or done.stderr[-2000:])
        return Image.open(picture).convert('RGB').crop((0, 0, size * columns, size * rows))
