"""Build/load a real ordinary GLB, verify explicit neutral local geometry
before any draw against independently decoded expected accessors. Demonstrate
a genuinely different prior asset fails before rendering or writing a PNG.
All input GLBs, name manifests and actual screenshot output are caller files.
Requires Playwright + local test Chromium; no network or remote services.
"""
import argparse,base64,json,os,subprocess,sys
from pathlib import Path
from playwright.sync_api import sync_playwright,Error
root=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(root/'base/qa'))
from topology_gate import GLB
from geometry_receipt import geometry_receipt,verify_geometry_receipt
p=argparse.ArgumentParser(description=__doc__);p.add_argument('asset',type=Path);p.add_argument('wrong',type=Path);p.add_argument('names',type=Path);p.add_argument('out',type=Path);p.add_argument('--chromium',default=os.environ.get('CHROMIUM_PATH'));a=p.parse_args()
a.out.mkdir(parents=True,exist_ok=True);out=a.out.resolve()
# A failed rerun must not leave yesterday's positive PNG/receipt looking
# like fresh evidence. Never silently overwrite a previous review artifact.
if any((out/name).exists() for name in ('positive.png','negative.png','receipt.json','actual.html')):
    raise ValueError('Use a fresh private receipt fixture output directory')
mapping=json.loads(a.names.read_text())
def independent(path):
 g=GLB(path);records=[]
 for row in mapping:
  m=g.sample(row['name'],0)
  records.append(dict(name=row['name'],positions=[x for v in m['pos'] for x in v],indices=m['idx']))
 return geometry_receipt(records)
expected=independent(a.asset);wrong=independent(a.wrong)
assert expected!=wrong,'Negative asset must actually differ in selected indexed geometry'
subprocess.run(['node','tools/qa/build-geometry-receipt-browser.mjs',str(a.asset.resolve()),str(a.names.resolve()),str(out/'actual.html')],cwd=root,check=True)
with sync_playwright() as pw:
 b=pw.chromium.launch(executable_path=a.chromium,args=['--no-sandbox','--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader','--disable-dev-shm-usage','--single-process'])
 tab=b.new_page(viewport={'width':420,'height':420});errors=[];net=[]
 tab.on('pageerror',lambda e:errors.append(str(e)));tab.on('request',lambda q:net.append(q.url) if q.url.startswith(('https:','http:')) else None)
 tab.goto((out/'actual.html').as_uri(),timeout=120000);tab.wait_for_function('!!window.fixtureReceipt',timeout=120000)
 try:tab.evaluate('(receipt)=>fixtureReceipt.capture(receipt)',wrong)
 except Error as e:
  assert 'Rendered geometry receipt mismatch' in str(e),e
 else:raise RuntimeError('A wrong actual source receipt unexpectedly passed')
 assert tab.evaluate('fixtureReceipt.drawCount()')==0
 reply=tab.evaluate('(receipt)=>fixtureReceipt.capture(receipt)',expected)
 verify_geometry_receipt(expected,reply['actual']);assert reply['draws']==1
 (out/'positive.png').write_bytes(base64.b64decode(reply['png'].split(',')[1]));assert not errors and not net
 b.close()
result={'expected':expected,'browser':reply['actual'],'wrongAsset':wrong,'wrongRejectedBeforeAnyDraw':True,'negativePngWritten':False,'geometrySpace':reply['geometrySpace'],'actualPositiveDraw':1}
(out/'receipt.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
