"""Build/load a real ordinary GLB, verify explicit neutral local geometry
before any draw against independently decoded expected accessors. Demonstrate
a genuinely different prior asset fails before rendering or writing a PNG.
All input GLBs, name manifests and actual screenshot output are caller files.
Requires websocket-client + an installed local test Chromium; no network or remote services.
"""
import argparse,base64,json,os,subprocess,sys,tempfile
from pathlib import Path
from stock_browser import StockBrowser,CDPError
p=argparse.ArgumentParser(description=__doc__);p.add_argument('asset',type=Path);p.add_argument('wrong',type=Path);p.add_argument('names',type=Path);p.add_argument('out',type=Path);p.add_argument('--chromium',default=os.environ.get('CHROMIUM_PATH'));p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[2],help='Pinned checkout root for isolated QA staging');a=p.parse_args()
root=a.root.resolve()
sys.path.insert(0,str(root/'base/qa'))
from topology_gate import GLB
from geometry_receipt import geometry_receipt,verify_geometry_receipt
a.out.mkdir(parents=True,exist_ok=True);out=a.out.resolve()
# A failed rerun must not leave yesterday's positive PNG/receipt looking
# like fresh evidence. Never silently overwrite a previous review artifact.
if any((out/name).exists() for name in ('positive.png','negative.png','receipt.json','actual.html','failure.json')):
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
# Only the run-owned browser scratch and this caller-scoped temporary
# evidence stage exist until teardown and all checks have succeeded.
with tempfile.TemporaryDirectory(dir=out,prefix='.stock-check-') as staging:
 stage=Path(staging)
 subprocess.run(['node','tools/qa/build-geometry-receipt-browser.mjs',str(a.asset.resolve()),str(a.names.resolve()),str(stage/'actual.html')],cwd=root,check=True)
 browser=StockBrowser(a.chromium,evidence_dir=out)
 try:
  with browser:
   with browser.context() as context:
    tab=context.page()
    tab.call('Emulation.setDeviceMetricsOverride',{'width':420,'height':420,'deviceScaleFactor':1,'mobile':False})
    tab.goto(browser.stage_html(stage/'actual.html').as_uri());tab.wait_for('!!window.fixtureReceipt')
    try:tab.evaluate('fixtureReceipt.capture('+json.dumps(wrong)+')')
    except CDPError as e:
     assert 'Rendered geometry receipt mismatch' in str(e),e
    else:raise RuntimeError('A wrong actual source receipt unexpectedly passed')
    assert tab.evaluate('fixtureReceipt.drawCount()')==0
    reply=tab.evaluate('fixtureReceipt.capture('+json.dumps(expected)+')')
    verify_geometry_receipt(expected,reply['actual']);assert reply['draws']==1
    errors=[e for e in tab.events if e.get('method')=='Runtime.exceptionThrown']
    net=[e['params']['request']['url'] for e in tab.events if e.get('method')=='Network.requestWillBeSent' and e['params']['request']['url'].startswith(('http:','https:'))]
    assert not errors and not net
 except BaseException as error:
  failure={'error':f'{type(error).__name__}: {error}','browserLifecycle':browser.cleanup_receipt,'publishedSuccess':False}
  (out/'failure.json').write_text(json.dumps(failure,indent=2)+'\n')
  raise
 assert browser.cleanup_receipt['ownership_complete'] and browser.cleanup_receipt['scratch_removed'] and not browser.cleanup_receipt['remaining_owned_pids']
 (stage/'positive.png').write_bytes(base64.b64decode(reply['png'].split(',')[1]))
 result={'expected':expected,'browser':reply['actual'],'wrongAsset':wrong,'wrongRejectedBeforeAnyDraw':True,'negativePngWritten':False,'geometrySpace':reply['geometrySpace'],'actualPositiveDraw':1,'browserLifecycle':browser.cleanup_receipt}
 (stage/'receipt.json').write_text(json.dumps(result,indent=2)+'\n')
 for name in ('actual.html','positive.png','receipt.json'):
  os.replace(stage/name,out/name)
 print(json.dumps(result,indent=2))
