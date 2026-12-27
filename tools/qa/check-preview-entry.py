"""Optional end-to-end smoke check of the built offline viewer, using real WebGL.

Run: python tools/qa/check-preview-entry.py dist/anime-pilot.html [--chromium PATH]
Requires Playwright with Chromium (or an existing browser passed via --chromium).
No role data, reference captures, external web requests or golden images needed.
"""
import argparse
import base64
import io
from pathlib import Path

from PIL import Image, ImageChops
from playwright.sync_api import sync_playwright


def image_from_url(uri):
    return Image.open(io.BytesIO(base64.b64decode(uri.split(",", 1)[1]))).convert("RGB")


def changed(a, b, threshold=4):
    channels = ImageChops.difference(a, b).split()
    return sum(ImageChops.lighter(ImageChops.lighter(channels[0], channels[1]), channels[2]).histogram()[threshold + 1:])


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("html", type=Path)
    cli.add_argument("--chromium", type=Path, help="optional supported browser executable")
    cli.add_argument("--software", action="store_true", help="use ANGLE/SwiftShader in CPU-only CI")
    opt = cli.parse_args()
    uri = opt.html.resolve(strict=True).as_uri()
    with sync_playwright() as pw:
        args = ["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--disable-dev-shm-usage"] if opt.software else []
        browser = pw.chromium.launch(executable_path=str(opt.chromium) if opt.chromium else None, args=args)
        page = browser.new_page(viewport={"width": 480, "height": 520}, device_scale_factor=1)
        errors = []
        page.on("pageerror", lambda err: errors.append(str(err)))

        def open_mode(query, expected):
            page.goto(uri + query, timeout=240000)
            page.wait_for_function("!!window.pilotStudy && !document.getElementById('loading')", timeout=240000)
            assert not errors, errors
            assert page.locator("#geometry-mode").input_value() == str(expected)
            return image_from_url(page.locator("#view canvas").evaluate("e => e.toDataURL('image/png')"))

        def render():
            return image_from_url(page.evaluate("window.pilotStudy.capture(26,'refined','ink',false,true,-2.3,-3.5)"))

        startup = open_mode("", 2)
        physical = render()
        page.locator("#geometry-mode").select_option("0")
        assert changed(physical, render(), 15) > 200, "comparison control did not switch geometry"
        page.locator("#geometry-mode").select_option("2")
        assert changed(physical, render()) < 100, "physical view did not restore"
        assert changed(startup, open_mode("?cage=1", 2)) < 100, "default opening camera or model drifted"
        assert changed(physical, render()) < 100, "default no longer matches explicit editable head"
        open_mode("?legacy=1", 0)
        open_mode("?plate=1", 0)
        open_mode("?plate=1&cage=1", 2)
        assert not errors, errors
        print("PASS: default, legacy and measurement routes; fixed/legacy/fixed round trip")
        browser.close()


if __name__ == "__main__":
    main()
