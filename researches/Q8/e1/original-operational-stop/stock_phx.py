"""PHX stock-only runtime adapter, same sealed JS stock measurement and rendering.
No source fitter/acquirer, only frozen candidate controls and original native source."""
import json,base64,hashlib,sys,time
from pathlib import Path
from PIL import Image,ImageDraw
D=Path(__file__).resolve().parent
H=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
J=lambda p:json.loads(Path(p).read_text())
assert len(sys.argv)==4
source,repo=Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve()
assert H(D/'STOCK-INPUT.sha256')==sys.argv[3] # explicit independent host release + exact transfer
for l in (D/'STOCK-INPUT.sha256').read_text().splitlines():
    h,p=l.split(maxsplit=1);assert not Path(p).is_absolute() and '..'not in Path(p).parts and H(D/p)==h
readiness=J(D/'PHX-STOCK-READINESS.json')
assert H(repo/'tools/qa/stock_browser.py')==readiness['existing_stock_browser_py_sha256']
sys.path.insert(0,str(repo/'tools/qa'))
from stock_browser import StockBrowser
cfg=json.loads((D/'evaluation-private/stock-expected.json').read_text())
assert H(source)==cfg['source_sha256']==readiness['actual_source_sha256']
freeze=J(D/'candidate-output-freeze.json');prediction=J(D/'held-candidates.json');native=J(D/'actual-native-result.json');truth=J(D/'evaluation-private/held-truth.json')
assert H(D/'held-candidates.json')==freeze['candidate_sha256']==native['actual_candidate_freeze_sha256']
assert H(D/'evaluation-private/held-truth.json')==native['actual_private_truth_sha256']
assert H(D/'stock-support/q8_stock.bundle.js')==readiness['stock_bundle_sha256']
expected={r['id']:r for r in prediction['rows']};source_truth={r['id']:r for r in truth['cases']}
assert len(expected)==len(source_truth)==18 and set(expected)==set(source_truth)
seen=set()
for row in cfg['states']:
    id,arm=row['id'],row['arm'];assert (id,arm) not in seen;seen.add((id,arm))
    if id=='neutral':
        assert arm=='T' and not row['clip'] and all(x==0 for x in row['morphs'].values())
    elif arm in ('A','B'):
        assert not row['clip'] and [row['morphs'][name]for name in ('Joy','Blink','ClosedSmile','CalmGaze')]==expected[id][arm]['coeff']
    else:
        assert arm=='T' and row['clip']==source_truth[id]['clip'] and row['time']==source_truth[id]['time_s']
assert len(seen)==55 and seen=={('neutral','T')}|{(id,arm)for id in expected for arm in ('T','A','B')}
cfg['asset']=base64.b64encode(source.read_bytes()).decode()
page=D/'evaluation-private'/'stock-page.html'
page.write_text('<!doctype html><meta charset="utf-8"><script>window.CFG='+json.dumps(cfg,separators=(',',':'))+'</script><script type="module">'+(D/'stock-support/q8_stock.bundle.js').read_text()+'</script>')
browser=StockBrowser(executable='/snap/bin/chromium',evidence_dir=D/'evaluation-private',startup_timeout=25,cleanup_timeout=12)
try:
 with browser:
  local=browser.stage_html(page)
  with browser.context() as ctx:
   p=ctx.page();p.goto(local.as_uri());p.wait_for("document.title==='READY'||document.title==='FAILED'",timeout=100)
   assert p.evaluate("document.title")== 'READY',p.evaluate("String(window.ERROR||'')")
   result=json.loads(p.evaluate("JSON.stringify(window.RECEIPT)"))
finally:
 if browser.cleanup_receipt is not None:(D/'stock-cleanup.json').write_text(json.dumps(browser.cleanup_receipt,indent=2,default=str)+'\n')
# Display actual source+candidate native stock crops only; no numerical rewrite.
boardrows=result.pop('boards');store=[]
for j,b in enumerate(boardrows):
 p=D/'evaluation-private'/f'stock-panel-{j:02d}.png';p.write_bytes(base64.b64decode(b.pop('png')));store.append({**b,'file':p.name,'sha256':H(p)})
result['actual_display_images']=store
result['actual_expected_config_sha256']=H(D/'evaluation-private/stock-expected.json')
result['host_route']='PHX existing verified stock only, no CPU fitter/evaluation replay'
result['frozen_candidate_sha256']=H(D/'held-candidates.json')
result['stock_input_manifest_sha256']=H(D/'STOCK-INPUT.sha256')
result['all_native_cpu_reference_within_.05mm']=all(r['actualCpuReferenceMaxMm']<=.05 for r in result['states'])
result['native_expected_state_count']=len(cfg['states']);assert len(result['states'])==len(cfg['states'])
(D/'actual-stock-receipt.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
from PIL import ImageFont
ids=list(dict.fromkeys(v['id']for v in store));W=320;board=Image.new('RGB',(W*3,(W+35)*len(ids)),(246,246,246));draw=ImageDraw.Draw(board)
try:font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',15)
except:font=ImageFont.load_default()
for i,id in enumerate(ids):
 for j,arm in enumerate(('T','A','B')):
  v=next(v for v in store if v['id']==id and v['arm']==arm);x=j*W;y=i*(W+35);draw.text((x+6,y+4),v['label']+' '+arm,font=font,fill=(0,0,0));board.paste(Image.open(D/'evaluation-private'/v['file']),(x,y+35))
board.save(D/'actual-stock-source-A-B.jpg',quality=90)
print('stock',len(result['states']),result['all_native_cpu_reference_within_.05mm'],'max mm',max(s['actualCpuReferenceMaxMm']for s in result['states']),flush=True)
