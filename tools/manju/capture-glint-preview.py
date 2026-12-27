"""Four actual source-calibrated standard-loader pigment comparisons. Use
--final to render the already exported pigment, with no added geometry.
Verify physical/pigment/color receipts before saving any actual pixels.
"""
import json,base64,hashlib,numpy as np,sys
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
from scipy.ndimage import label, gaussian_filter
from playwright.sync_api import sync_playwright
root=Path(__file__).resolve().parents[2];sys.path.insert(0,str(root/'base/qa'));from geometry_receipt import geometry_receipt,verify_geometry_receipt
import argparse,os
arg=argparse.ArgumentParser(description=__doc__);arg.add_argument('asset',type=Path);arg.add_argument('candidate',type=Path);arg.add_argument('calibration',type=Path);arg.add_argument('source_and_r76_render',type=Path);arg.add_argument('out',type=Path);arg.add_argument('--final',action='store_true',help='Render actual already-exported standard pigment, no added preview geometry');arg.add_argument('--preview-render',type=Path,help='Compare actual new final PNGs to prior actual candidate preview');a=arg.parse_args();o=a.out;o.mkdir(exist_ok=True,parents=True);P=json.load(open(a.candidate));expected=geometry_receipt([dict(name=r['name'],positions=np.array(r['P']).reshape(-1).tolist(),indices=np.array(r['F']).reshape(-1).tolist())for r in P]);cbytes=b''.join(np.array(r['C'],dtype='<f4').tobytes()for r in P);C=json.load(open(a.calibration));cal=C['common_pose'];old=a.source_and_r76_render;base=old;source=json.load(open(old/'render-geometry-receipt.json'));sel=[0,18,42,198];V={v['frame']:v for v in C['fit']+C['holdout']}

with sync_playwright() as w:
 b=w.chromium.launch(executable_path=os.environ.get('CHROMIUM_PATH'),headless=True,args=['--no-sandbox','--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader','--disable-dev-shm-usage']);page=b.new_page();page.on('pageerror',lambda e:print('pageerror',e,flush=True));page.goto((root/'dist/manju/glint-preview.html').resolve().as_uri(),timeout=180000);page.wait_for_function('!!window.glintStudy',timeout=180000);r=page.evaluate('(x)=>glintStudy.load(...x)',[base64.b64encode(a.asset.read_bytes()).decode(),a.final]);verify_geometry_receipt(expected,r['pigment']);verify_geometry_receipt(source,r['physical']);assert r['colors']['sha256']==hashlib.sha256(cbytes).hexdigest() and r['colors']['bytes']==len(cbytes) and r['opaque'];(o/'actual-standard-glint-receipt.json').write_text(json.dumps(r,indent=2));print(r,flush=True);page.evaluate('(x)=>glintStudy.pose(...x)',[cal['roll_deg'],cal['pitch_deg'],cal['scale']]);
 for n in sel:
  v=V[n]
  for mode in (['new']if a.final else ['old','new','off']):
   z=page.evaluate('(x)=>glintStudy.draw(...x)',[mode,v['yaw_deg'],*v['offset'],520,1.65]);(o/f'{mode}-{n}.png').write_bytes(base64.b64decode(z.split(',')[1]))
  print(n,flush=True)
 b.close()
if a.final:
 if a.preview_render:
  rows=[]
  for n in sel:
   A=np.asarray(Image.open(o/f'new-{n}.png').convert('RGB')).astype(int);B=np.asarray(Image.open(a.preview_render/f'new-{n}.png').convert('RGB')).astype(int);rows.append({'frame':n,'mean_abs_RGB_difference':float(np.mean(abs(A-B))),'identical_png':(o/f'new-{n}.png').read_bytes()==(a.preview_render/f'new-{n}.png').read_bytes()})
  (o/'final-preview-actual-pixel-comparison.json').write_text(json.dumps(rows,indent=2));print(rows)
 sys.exit(0)
rows=[]
for n in sel:
 A,B,Z,S,Y=[np.array(Image.open(q).convert('RGB')).astype(float)for q in [o/f'old-{n}.png',o/f'new-{n}.png',o/f'off-{n}.png',base/f'raw-{n}.png',old/f'model-{n}.png']];crop=np.s_[90:250,85:435];A=A[crop];B=B[crop];Z=Z[crop];S=S[crop];Y=Y[crop];
 def metrics(v):
  d=(v-Z).max(2);m=d>3;L,k=label(m);cnt=np.bincount(L.ravel())[1:];return {'visible_px_delta_gt3':int(m.sum()),'mean_rgb_brightening':float(d[m].mean())if m.any()else 0,'components_atleast2':int((cnt>=2).sum()),'single_pixels':int((cnt==1).sum()),'max_component':int(cnt.max(initial=0))}
 # True source is unseparated. Low-frequency glare is not a ground-truth
 # pigment segmentation, so report visible overlay support and compare
 # source actual qualitative, not whole image MAE as decoration accuracy.
 rows.append(dict(frame=n,old=metrics(A),new=metrics(B),baseline_model_mae=float(np.mean(abs(A-Y)))))
(o/'glint-visible-diagnostic.json').write_text(json.dumps(rows,indent=2));print(rows)
W=240;H=215;s=Image.new('RGB',(W*4,3*H+32),'#f5f2ef');d=ImageDraw.Draw(s);f=ImageFont.truetype('DejaVuSans.ttf',15);d.text((6,4),'Source / frozen R76 old pigment / actual continuous opaque pigment',font=f,fill='#302f40');
for i,n in enumerate(sel):
 for j,q in enumerate([base/f'raw-{n}.png',o/f'old-{n}.png',o/f'new-{n}.png']):
  im=Image.open(q).convert('RGB').crop((90,80,430,360));im.thumbnail((W-4,H));s.paste(im,(i*W+2,28+j*H))
s.save(o/'source-old-continuous-brush.jpg',quality=90)
