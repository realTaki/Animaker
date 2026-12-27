"""Frozen-camera actual full face rendering for each selected source-frame view.
Raw color mask is evidence of visible skin only; no pixel warp or inferred missing views.
The fit set and independent angular holdout set are drawn separately.
"""
import argparse,base64,os,json,sys,hashlib
from PIL import Image,ImageDraw,ImageFont
from pathlib import Path
import numpy as np
from scipy import ndimage
from playwright.sync_api import sync_playwright
p=argparse.ArgumentParser();p.add_argument('video',type=Path);p.add_argument('calibrated',type=Path);p.add_argument('out',type=Path);p.add_argument('--baseline',default='direct-dense');p.add_argument('--candidate',default='semantic-full');p.add_argument('--baseline-audit',type=Path);p.add_argument('--candidate-audit',type=Path);a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True)
root=Path(__file__).resolve().parents[2];sys.path.insert(0,str(root/'base/fitting'));sys.path.insert(0,str(root/'base/qa'));from multiview import decode_local_video
from geometry_receipt import geometry_receipt,verify_geometry_receipt
f=json.loads(a.calibrated.read_text());cfg=f['config'];pose=f['common_pose'];views=f['fit']+f['holdout'];size=460;span=1.75;vertical=-.235
with sync_playwright() as pw:
 browser=pw.chromium.launch(executable_path=os.environ.get('CHROMIUM_PATH'),headless=True,args=['--no-sandbox','--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader','--disable-dev-shm-usage'])
 page=browser.new_page(viewport={'width':size,'height':size});page.goto((root/'dist/manju/calibrated.html').as_uri(),timeout=150000,wait_until='domcontentloaded');page.wait_for_function('!!window.cageStudy',timeout=150000)
 receipts={}
 for kind,audit in [(a.baseline,a.baseline_audit),(a.candidate,a.candidate_audit)]:
  if audit:
   q=page.evaluate('(kind)=>cageStudy.geometryReceipt(kind)',kind);H=json.loads((audit/'head-geometry.json').read_text());P=np.asarray(H['vertices']).reshape(-1).tolist();F=np.asarray(H['faces']).reshape(-1).tolist()
   if q['shape']!=kind:raise RuntimeError('Rendered an unexpected neutral head')
   try:verify_geometry_receipt(geometry_receipt([dict(name='HEAD',positions=P,indices=F)]),q)
   except ValueError as err:raise RuntimeError(f'Actual neutral head mismatch for {kind}: {q}') from err
   receipts[kind]=q
 if receipts:
  (a.out/'render-geometry-receipt.json').write_text(json.dumps(dict(heads=receipts,html_sha256=hashlib.sha256((root/'dist/manju/calibrated.html').read_bytes()).hexdigest()),indent=2))
 for kind in [a.baseline,a.candidate]:
  for v in views:
   payload=[kind,pose['roll_deg'],pose['pitch_deg'],pose['scale'],v['yaw_deg'],*v['offset'],size,span,vertical]
   b=page.evaluate('(v)=>cageStudy.draw(...v)',payload);(a.out/(kind+'-'+str(v['frame'])+'.png')).write_bytes(base64.b64decode(b.split(',')[1]))
  print('rendered',kind,len(views),flush=True)
 browser.close()
head=cfg['head_height_px'];cx,cy=cfg['image_center'];cy-=vertical*head;step=(span*head)/size
frames=decode_local_video(a.video,cfg['image_width']//2,cfg['image_height']//2)
def raw(n):return Image.fromarray(frames[n]).transform((size,size),Image.Transform.AFFINE,(step/2,0,(cx-span*head/2)/2,0,step/2,(cy-span*head/2)/2),Image.Resampling.BICUBIC,fillcolor=(237,232,226))
def skin(im):
 a=np.asarray(im).astype(int);r,g,b=a.transpose(2,0,1);return (r-g>12)&(r-b>19)&(r>150)
def sides(mask,y):
 vals=[]
 for yy in range(y-1,y+2):
  if 0<=yy<mask.shape[0]:
   xx=np.flatnonzero(ndimage.binary_closing(mask[yy],structure=np.ones(5)))
   if len(xx)>8:vals.append([xx.min(),xx.max()])
 return np.median(vals,axis=0) if vals else None
def row_to_px(y):return round((y-cy+span*head/2)/step)
# Actual visible edge metrics (same source bands as fitting); interpolation of
# reference at original pixels is a sampling operation, not a shape deformation.
font=lambda s:ImageFont.truetype('DejaVuSans.ttf',s)
records=[];tiles={}
for v in views:
 n=v['frame'];imgs=[raw(n),*[Image.open(a.out/f'{k}-{n}.png').convert('RGB') for k in [a.baseline,a.candidate]]];ms=list(map(skin,imgs))
 ay=abs((v['yaw_deg']+180)%360-180);st=170
 ghost=Image.blend(imgs[0],Image.new('RGB',(size,size),'white'),.54);gd=ImageDraw.Draw(ghost)
 err=[[],[]]
 for k,col in enumerate(['#c72c83','#db8533','#008eac']):
  last=None
  for py in range(st,663,3):
   yy=row_to_px(py);b=sides(ms[k],yy);ref=sides(ms[0],yy)
   if b is None:last=None;continue
   if k and ref is not None:err[k-1].extend(abs(b-ref)*step/head)
   if last is not None:
    for j in [0,1]:gd.line((last[1][j],last[0],b[j],yy),fill=col,width=3)
   last=(yy,b)
 records.append(dict(frame=n,yaw_deg=v['yaw_deg'],angle_bin=v['angle_bin'],group=v['split'],old=float(np.mean(err[0])) if err[0] else None,new=float(np.mean(err[1])) if err[1] else None,samples=len(err[0]),new_samples=len(err[1])))
 tiles[n]=(imgs,ghost)
 if not err[0] or not err[1]:print('unscored',n)
def make_grid(group,subset,idx):
 W=214;cols=min(6,len(subset));rows=(len(subset)+cols-1)//cols
 out=Image.new('RGB',((W+8)*cols+12,(W+38)*rows+68),'#f6f2ef');d=ImageDraw.Draw(out)
 d.text((10,7),f'{group.upper()} / actual semantic face contours, sheet {idx}',font=font(19),fill='#262438')
 d.text((10,34),'Raw magenta  •  prior mesh orange  •  new face cyan',font=font(14),fill='#5c5666')
 for i,v in enumerate(subset):
  n=v['frame'];row=records[views.index(v)];x=8+i%cols*(W+8);y=61+i//cols*(W+38)
  out.paste(tiles[n][1].resize((W,W),Image.Resampling.LANCZOS),(x,y))
  d.text((x+3,y+W+1),f"#{n:03d} / {n/cfg['fps']:.2f}s / {v['yaw_deg']%360:.1f}°",font=font(12),fill='#272638')
  d.text((x+3,y+W+16),f"edges {row['old']*100:.2f}→{row['new']*100:.2f}% H" if row['old'] is not None and row['new'] is not None else "insufficient skin evidence",font=font(11),fill='#5c5666')
 out.save(a.out/f'{group}-face-overlay-{idx}.jpg',quality=93)
for g in ['fit','holdout']:
 vs=f[g]
 for i in range(0,len(vs),12):make_grid(g,vs[i:i+12],i//12+1)
# Six representative fit views and up to six fully withheld views, showing actual
# render separately from overlays. Never fill angles that were not observed.
for g in ['fit','holdout']:
 vs=f[g]
 uniq={};
 for v in vs:uniq.setdefault(v['angle_bin'],v)
 uv=list(uniq.values())
 sel=[uv[i] for i in np.linspace(0,len(uv)-1,min(6,len(uv)),dtype=int)]
 W=226;out=Image.new('RGB',((W+7)*len(sel)+12,3*(W+25)+65),'#f6f2ef');d=ImageDraw.Draw(out)
 d.text((10,8),f'{g.upper()} / source video and actual fixed-mesh renders',font=font(18),fill='#262438')
 for j,l in enumerate(['RAW SOURCE / camera calibrated jointly','BASELINE / '+a.baseline,'ACTUAL CANDIDATE / '+a.candidate]):
  d.text((8,31+j*(W+25)),l,font=font(12),fill='#5c5666')
 for i,v in enumerate(sel):
  x=8+i*(W+7);n=v['frame'];imgs=tiles[n][0]
  for j,im in enumerate(imgs):out.paste(im.resize((W,W),Image.Resampling.LANCZOS),(x,45+j*(W+25)))
  d.text((x+2,3*(W+25)+31),f"#{n:03d} / {v['yaw_deg']%360:.1f}°",font=font(13),fill='#262438')
 out.save(a.out/f'{g}-face-comparison.jpg',quality=94)
def stats(group):
 sub=[r for r in records if r['group']==group and r['old'] is not None and r['new'] is not None];bins=sorted(set(r['angle_bin'] for r in sub))
 return {'count':len(sub),'bins':len(bins),'old':float(np.mean([np.mean([r['old'] for r in sub if r['angle_bin']==b]) for b in bins])),'new':float(np.mean([np.mean([r['new'] for r in sub if r['angle_bin']==b]) for b in bins]))}
report={'fit':stats('fit'),'holdout':stats('holdout'),'records':records};(a.out/'face-pixel-report.json').write_text(json.dumps(report,indent=2));print(json.dumps({k:report[k] for k in ['fit','holdout']},indent=2))
