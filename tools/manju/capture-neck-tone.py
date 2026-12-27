"""Fixed physical neck-tone and attached mandibular ink rendering.
Independently verify actual browser indexed head geometry AND separately
verified little-endian COLOR_0 digest against real standard GLB. The green
anatomical support mask is diagnostic, not a material or exported asset.
Actual experimental variants share frozen geometry; no reference image
is provided to the browser."""
import argparse,base64,hashlib,json,os,sys
from pathlib import Path
import numpy as np
from playwright.sync_api import sync_playwright
p=argparse.ArgumentParser();p.add_argument('prior_glb',type=Path);p.add_argument('candidate_glb',type=Path);p.add_argument('calibration',type=Path);p.add_argument('arc_report',type=Path);p.add_argument('out',type=Path);p.add_argument('--full-ink',action='store_true');a=p.parse_args()
root=Path(__file__).resolve().parents[2];sys.path.insert(0,str(root/'base/qa'))
from topology_gate import GLB
from geometry_receipt import geometry_receipt,verify_geometry_receipt
def get(g,name):
 q=g.sample(name,0);return geometry_receipt([dict(name='HEAD',positions=np.array(q['pos']).reshape(-1).tolist(),indices=q['idx'])])
def color(g,name):
 q=g.sample(name,0);K=q['attrs']['COLOR_0'];x=np.array(g.values(K),dtype='<f4');assert x.ndim==2 and x.shape[1]==3 and np.isfinite(x).all()
 return dict(count=x.size,sha256=hashlib.sha256(x.tobytes()).hexdigest())
old,new=GLB(a.prior_glb),GLB(a.candidate_glb);head='semantic_063_head'
expected=get(old,head);verify_geometry_receipt(expected,get(new,head))
priorColor,selectedColor=color(old,head),color(new,head);assert priorColor!=selectedColor
stroke=[v['name'] for v in new.doc['nodes'] if v.get('extras',{}).get('semanticName')=='fixed mandibular surface rim' and 'mesh' in v];assert len(stroke)==1;expectedStroke=get(new,stroke[0])
C=json.loads(a.calibration.read_text());pose=C['common_pose'];D=json.loads(a.arc_report.read_text());V=C['fit']+C['holdout'];views=[q for q in V if q['frame'] in {o['frame'] for o in D['observations']}]
b='semantic-face-sculpt-balanced-eye-faceted-aperture-ink-cheek-jaw-earlobe-ear-rim-earink-ear-topology-retopo-fork'
kinds={'prior':b,**{'tone'+str(i):b.replace('-jaw-','-jaw-tone'+str(i)+'-') for i in range(3)},'mask':b.replace('-jaw-','-jaw-mask-'),'ink':b.replace('-jaw-','-jaw-tone2-jawink-')}
a.out.mkdir(exist_ok=True,parents=True);receipts={}
with sync_playwright() as pw:
 br=pw.chromium.launch(executable_path=os.environ.get('CHROMIUM_PATH'),headless=True,args=['--no-sandbox','--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader','--disable-dev-shm-usage']);page=br.new_page(viewport={'width':460,'height':460});html=root/'dist/manju/calibrated.html';page.goto(html.as_uri(),timeout=150000,wait_until='domcontentloaded');page.wait_for_function('!!window.cageStudy',timeout=150000)
 for name,kind in kinds.items():
  q=page.evaluate('(kind)=>cageStudy.materialReceipt(kind)',kind);verify_geometry_receipt(expected,q['position']);assert q['kind']==kind
  if name=='prior':assert q['color']==priorColor,'prior actual color mismatch'
  if name in ['tone2','ink']:assert q['color']==selectedColor,'actual final fixed color mismatch'
  if name=='ink':verify_geometry_receipt(expectedStroke,q['stroke'])
  else:assert q['stroke'] is None
  receipts[name]=q;print(name,'actual receipts',q['color'],q['stroke'],flush=True)
 # Every variant's receipt is verified before producing evidence images.
 for name,kind in kinds.items():
  vv=V if a.full_ink and name in ['prior','tone2','ink'] else views
  for v in vv:
   payload=[kind,pose['roll_deg'],pose['pitch_deg'],pose['scale'],v['yaw_deg'],*v['offset'],460,1.75,-.235]
   data=page.evaluate('(v)=>cageStudy.draw(...v)',payload);(a.out/f"{name}-{v['frame']}.png").write_bytes(base64.b64decode(data.split(',')[1]))
  print('rendered',name,len(vv),flush=True)
 (a.out/'receipts.json').write_text(json.dumps(dict(receipts=receipts,html_sha256=hashlib.sha256(html.read_bytes()).hexdigest(),actual_standard_assets={k:hashlib.sha256(q.read_bytes()).hexdigest() for k,q in [('prior',a.prior_glb),('candidate',a.candidate_glb)]},verified_head_and_selected_colour_and_stroke=True),indent=2));br.close()
