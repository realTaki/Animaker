"""Actual ordinary RGB/semantic ID readbacks, no 2D replacement of geometry."""
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import numpy as np,json,hashlib,os
from scipy import ndimage as ndi
D=Path(__file__).parent
OBS=json.loads((D/'observations.json').read_text());fit=json.loads((D/'fit-receipt.json').read_text())
sheet=Image.open(os.environ['E4_SHEET']).convert('RGB');neutral=Image.open(os.environ['E4_NEUTRAL_PNG']).convert('RGB')
cfg=json.loads((D/'anchors.json').read_text());xs=cfg['sheetCuts']['x'];ys=cfg['sheetCuts']['y']
ims={a:Image.open(D/f'{a}-actual.png').convert('RGB') for a in ['generic','personal']}
W,H=360,390;fon=ImageFont.load_default()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def crop(a,j,i):return ims[a].crop((i*W,j*H,(i+1)*W,(j+1)*H))
def reg(j):
 k,l=divmod(j,3);s=sheet.crop((xs[l],ys[k],xs[l+1],ys[k+1]));m=np.array(OBS['panels'][j]['M']);o=np.array(OBS['panels'][j]['offset']);inv=np.linalg.inv(m);b=-o@inv
 # PIL output x,y -> original current crop row-vector (x,y) inv.
 return s.transform((480,520),Image.Transform.AFFINE,(inv[0,0],inv[1,0],b[0],inv[0,1],inv[1,1],b[1]),Image.Resampling.BICUBIC,fillcolor=(181,185,193))
def tile(im):return im.crop((82,145,400,432)).resize((155,140),Image.Resampling.LANCZOS)
def tile_actual(a,j,i):return tile(crop(a,j,i).resize((480,520),Image.Resampling.LANCZOS))
canvas=Image.new('RGB',(1419,570),'#f5f3ee');d=ImageDraw.Draw(canvas);d.text((12,7),'Q4/e4 | Real Pilot neutral rig: eyebrow deformation only; eyes and mouth fixed. Source proposals change multiple features.',fill='#182433')
for j,r in enumerate(OBS['panels']):
 y=25+(j//3)*180;x=(j%3)*473;d.text((x+5,y),r['id'].upper(),fill='#182433')
 for k,(im,title) in enumerate([(tile(reg(j)),'registered source'),(tile_actual('generic',j+1,0),'generic'),(tile_actual('personal',j+1,0),'personalized')]):
  d.text((x+5+k*157,y+14),title,fill='#42536b');canvas.paste(im,(x+k*157,y+27))
canvas.save(D/'actual-comparison.jpg',quality=94)
# Full head for most pronounced emotional contrasts and both held oblique
# views, each ordinary real render, no oblique generated truth.
cols=[4,5,6,8];board=Image.new('RGB',(4*235,6*210+28),'#f5f3ee');d=ImageDraw.Draw(board)
d.text((6,7),'Same native rig, actual fixed angles +40 / 0 / -40; eyebrow only (no target oblique truth)',fill='#182433')
for i,j in enumerate(cols):
 for r,(a,ang) in enumerate([(a,b) for a in ['generic','personal'] for b in [1,0,2]]):
  x=i*235;y=28+r*210;d.text((x+5,y+3),f'{OBS["panels"][j-1]["id"]} {a} { [0,40,-40][ang]:+d} deg',fill='#182433');im=tile_actual(a,j,ang).resize((220,188),Image.Resampling.LANCZOS);board.paste(im,(x+5,y+16))
board.save(D/'actual-held-oblique.jpg',quality=93)
# Front actual pixel identities; only changes on true original or moving
# eyebrow IDs (+2px AA guard) are expected for an unchanged model and light.
def ids(a,j):
 a=np.asarray(a);rr=a[:,:,0]>a[:,:,2]+40.;gg=a[:,:,1]>a[:,:,2]+40.;return rr,gg
report={}
for a in ims:
 base=np.asarray(crop(a,0,0));baseID=np.asarray(crop(a,0,3));old=ids(baseID,0);rr=[]
 for j,r in enumerate(OBS['panels'],1):
  im=np.asarray(crop(a,j,0));id0=np.asarray(crop(a,j,3));new=ids(id0,j)
  guard=ndi.binary_dilation(old[0]|old[1]|new[0]|new[1],iterations=2)
  delta=np.max(np.abs(im.astype(int)-base.astype(int)),axis=2);diff=delta>0
  rr.append({'id':r['id'],'visibleBrowPixels':[int(n.sum()) for n in new],'allRGBChangedPx':int(diff.sum()),'outsideBrowUnionDilation2ChangedPx':int((diff&~guard).sum()),'outsideBrowUnionDilation2ChangedGt3Px':int(((delta>3)&~guard).sum()),'outsideMaxChannelDifference':int(delta[~guard].max())})
 report[a]=rr
A=np.asarray(crop('generic',0,0));B=np.asarray(crop('personal',0,0))
neutralDiff=np.max(np.abs(A.astype(int)-B.astype(int)),axis=2)
held={}
for a in ims:
 im=Image.open(D/f'{a}-heldid.png').convert('RGB');rr=[]
 for j in range(10):
  rows=[]
  for i,yaw in enumerate([40,-40]):
   z=np.asarray(im.crop((i*W,j*H,(i+1)*W,(j+1)*H)));left,right=ids(z,j);rows.append({'yaw':yaw,'visibleBrowPx':[int(left.sum()),int(right.sum())]})
  rr.append({'id':'neutral' if j==0 else OBS['panels'][j-1]['id'],'views':rows})
 held[a]={'rows':rr,'sha256':sha(D/f'{a}-heldid.png'),'receiptSha256':sha(D/f'{a}-heldid.png.json')}
m={'neutralRGBExact':bool(np.array_equal(A,B)),'neutralChangedPixels':int((neutralDiff>0).sum()),'neutralMaxChannelDifference':int(neutralDiff.max()),'heldObliqueBrowID':held,'frontPixelReadback':report,'actualSha256':{a:sha(D/f'{a}-actual.png') for a in ims},'actualReceiptSHA256':{a:sha(D/f'{a}-actual.png.json') for a in ims},'actualComparisonSha256':sha(D/'actual-comparison.jpg'),'actualHeldObliqueSha256':sha(D/'actual-held-oblique.jpg')}
(D/'raster-receipt.json').write_text(json.dumps(m,indent=2)+'\n')
print(json.dumps(m,indent=2))
