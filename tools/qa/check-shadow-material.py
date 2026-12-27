"""Live GPU regression for the shared toon material. From a checkout with dependencies:
CHROMIUM_PATH=/path/to/chromium python tools/qa/check-shadow-material.py
Uses a neutral box and plane, no character or source art. Local in-memory bundle;
never modifies GLBs/material source or needs a network service. Pillow/NumPy/Playwright.
"""
import base64
import os
import subprocess
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright


def test(root, source_path):
    bundle = subprocess.run([str(root/'node_modules/.bin/esbuild'), str(source_path),
                             '--bundle', '--log-level=error'], capture_output=True, check=True).stdout
    errors = []
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=os.getenv('CHROMIUM_PATH'),
            args=['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader',
                  '--disable-dev-shm-usage', '--single-process'])
        tab = browser.new_page()
        tab.on('console', lambda v: errors.append(v.text) if v.type == 'error' else None)
        tab.on('pageerror', lambda v: errors.append(str(v)))

        def route(r):
            if r.request.url == 'http://shadow-test.local/':
                r.fulfill(body='<body><script src="app.js"></script>', content_type='text/html')
            elif r.request.url == 'http://shadow-test.local/app.js':
                r.fulfill(body=bundle, content_type='text/javascript')
            else:
                r.abort()
        tab.route('http://shadow-test.local/**', route)
        tab.goto('http://shadow-test.local/');tab.wait_for_function('!!window.shot')
        footprints = []
        for direction in (-1, 1):
            for caster in (False, True):
                frames = []
                for enabled in (False, True, False):
                    data = tab.evaluate('args => window.shot(...args)', [enabled, direction, caster])
                    with Image.open(BytesIO(base64.b64decode(data.split(',', 1)[1]))) as im:
                        frames.append(np.asarray(im.convert('RGB')).astype(int))
                np.testing.assert_array_equal(frames[0], frames[2])
                delta = np.abs(frames[0]-frames[1]).max(2)
                if not caster:
                    assert delta.max() == 0, 'No casting geometry must leave the receiver unchanged'
                else:
                    mask = delta > 3
                    assert mask.sum() > 100, 'Missing physical caster'
                    footprints.append(mask)
        browser.close()
    if errors:
        raise RuntimeError('\n'.join(errors))
    assert np.count_nonzero(footprints[0] ^ footprints[1]) > 200, 'Light direction must move the shadow'
    print('PCF lights:', [int(x.sum()) for x in footprints], 'pixels; restored receiver/zero casters exact.')


if __name__ == '__main__':
    # The second argument is optional for an isolated staging checkout only.
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[2])
    p.add_argument('--fixture', type=Path, default=Path(__file__).with_name('shadow-material-web.ts'))
    a = p.parse_args()
    test(a.root.resolve(), a.fixture.resolve())
