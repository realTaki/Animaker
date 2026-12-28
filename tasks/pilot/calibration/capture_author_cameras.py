"""Emit the live fixed-camera RGB matrices to verify independent GLB passes.
Input: locally built Pilot viewer HTML, not a remote project or source drawing.
"""
import argparse
import json
import os
from pathlib import Path


def capture(html, angles):
    from playwright.sync_api import sync_playwright
    if not html.is_file():
        raise ValueError('Build the local viewer first')
    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=os.getenv('CHROMIUM_PATH'),
            args=['--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader','--disable-dev-shm-usage','--single-process'])
        page = browser.new_page(viewport={'width':480,'height':520}, device_scale_factor=1)
        page.goto(html.resolve().as_uri()+'?plate=1&cage=1',timeout=180000)
        page.wait_for_function('!!window.pilotStudy',timeout=180000)
        page.evaluate('window.pilotStudy.geometryMode(2);window.pilotStudy.bareHead(false)')
        matrices={}
        for a in angles:
            matrices[str(a)] = page.evaluate('a=>{const m=window.pilotStudy;m.captureAuthor(a);return m.currentCamera()}',a)
        browser.close()
    return matrices


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('html',type=Path)
    p.add_argument('json',type=Path)
    p.add_argument('--angles',default='0,26,90')
    a=p.parse_args(); result=capture(a.html,[int(x) for x in a.angles.split(',')])
    a.json.write_text(json.dumps(result,indent=2)+'\n')
