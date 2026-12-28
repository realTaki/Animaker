"""Compose the actual source and actual ordinary GLTFLoader captures; no rerender or geometry change."""
from pathlib import Path
import os,hashlib,json
import numpy as np
from scipy.ndimage import binary_erosion,distance_transform_edt
from PIL import Image,ImageDraw,ImageFont
D=Path(__file__).parent;src=Path(os.environ.get('E13_BASE_STUDY','/workspace/animaker-manju-model62/dist/manju-study'));extra=src/'native-face-template/complete-head'
F=[0,45,86,115,138,176];C=json.loads((D/'cameras.json').read_text())
W,H=310,360
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def asset(f,mask=False):
 return (extra/(('whole' if mask else 'source')+f'-f{f:03}.png')) if f in [45,115] else src/'source'/(( 'whole' if mask else 'crop')+f'-f{f:03}.png')
def open_rgb(p):return Image.open(p).convert('RGB')
def sub(im,row,col):return im.crop((col*W,row*H,(col+1)*W,(row+1)*H))
fontpath='/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
def font(n):return ImageFont.truetype(fontpath,n) if Path(fontpath).exists() else ImageFont.load_default(size=n)
def label(d,x,y,s,n=20):d.text((x,y),s,font=font(n),fill='#102036')
def boardtiles(tiles,rows,captions,title,out,footer):
 h=74; gap=34;width= len(captions)*W; height=h+len(rows)*(H+gap)+50
 im=Image.new('RGB',(width,height),'#f8f6f0');d=ImageDraw.Draw(im)
 label(d,18,10,title,31)
 for j,s in enumerate(captions):label(d,j*W+16,51,s,20)
 for i,tag in enumerate(rows):
  y=h+i*(H+gap);label(d,12,y+3,tag,22)
  for j,t in enumerate(tiles[i]):im.paste(t,(j*W,y+gap))
 label(d,12,height-34,footer,18)
 im.save(D/out,quality=89,subsampling=0)
 cap=json.loads((D/'actual-static.png.json').read_text())
 return im
static=open_rgb(D/'actual-static.png')
id_available=(D/'actual-id.png').exists()
if id_available:
 idim=np.asarray(open_rgb(D/'actual-id.png'));assert idim.shape==(2*H,6*W,3)
else:
 # No fake semantic capture. The already-frozen same-angle actual clay
 # is a clean background; use explicitly labeled RGB foreground segmentation.
 idim=np.asarray(static.crop((0,2*H,6*W,4*H))).astype(np.int16)

source=[open_rgb(asset(f)) for f in F];rows=[source,[sub(static,0,j)for j in range(6)],[sub(static,1,j)for j in range(6)],[sub(static,3,j)for j in range(6)],[sub(static,4,j)for j in range(6)]]
# Real edge support valid region excludes unobserved lower neck/collar transition.
metric=[];overlay=[]
for j,f in enumerate(F):
 mask=np.asarray(Image.open(asset(f,True)).convert('L'))>127
 assert mask.shape==(H,W)
 # Erode from entire true domain then limit edge ROI, not artificial cropped-edge scores.
 e0=mask&~binary_erosion(mask);roi=np.ones_like(mask);roi[309:]=0;roi[:25]=0
 r={'frame':f,'yawPrior':C['frames'][str(f)]['yaw'],'sourceRGBsha256':sha(asset(f)), 'sourceMaskSHA256':sha(asset(f,True))}
 pair=[]
 for a in range(2):
  tile=idim[a*H:(a+1)*H,j*W:(j+1)*W]
  if id_available:m=np.all(tile>127,axis=2)
  else:
   background=tile[0,0];m=np.max(np.abs(tile-background),axis=-1)>8
  e=m&~binary_erosion(m);u=e0&roi;v=e&roi
  dp=(distance_transform_edt(~e)[u]);ds=(distance_transform_edt(~e0)[v])
  score={'iouObservedUpper':float(np.sum(mask&m&roi)/np.sum((mask|m)&roi)),'symmetricContourDistancePx':float((dp.mean()+ds.mean())/2),'sourceEdgePixels':int(u.sum()),'actualEdgePixels':int(v.sum())}
  pair.append((m,e));r['Aplus'if a==0 else 'B']=score
 metric.append(r)
 canvas=np.asarray(source[j]).astype(float);canvas=(canvas*.56+255*.44).astype('uint8')
 # shared red, cyan actual B, yellow actual A; widen two pixels for readable figure
 from scipy.ndimage import binary_dilation
 canvas[binary_dilation(e0&roi)]=[234,45,48]
 canvas[pair[0][1]&roi]=[255,200,0]
 canvas[binary_dilation(pair[1][1]&roi)]=[0,183,210]
 overlay.append(Image.fromarray(canvas))
rows.append(overlay)
boardtiles(rows,['SOURCE (actual generated bare-head frame)','A+  historical head with added true oral modules','B  native modular head, 11,774 physical triangles','B  real clay (same mesh and fixed light)','B  actual visible triangulated wire','SOURCE red / A+ yellow / B cyan (upper observed boundary)'],[f'f{f:03}  {C["frames"][str(f)]["yaw"]:+g}° prior' for f in F],'Manju Q2/e13 — Bare head structural comparison','actual-source-comparison.jpg','Same registered approximate cameras; source yaw unknown, not measured 3D truth. Actual source and normal renderer screenshots.')
motion=open_rgb(D/'actual-motion.png')
boardtiles([[sub(motion,i,j)for j in range(5)]for i in range(4)],['A+  front','A+  +35°','B  front','B  +35°'],['Neutral','Blink half','Blink near closed','Mouth small','Mouth wide'],'Manju — actual GLTFLoader / AnimationMixer pose comparison','actual-motion-comparison.jpg','Same actual historical clip timing; independent geometry/morphs. No expression target images available.')
part=open_rgb(D/'actual-parts.png')
boardtiles([[sub(part,i,j)for j in range(4)]for i in range(2)],['Independent component visibility controls (no moving parts in rest)','Oral opening at mouth-wide, isolated true cavity and actual separate ear meshes'],['Actual holes','Oblique / cavity','Moving lids / teeth','Closed globes / ears'],'Manju — physical component isolation','actual-modules-comparison.jpg','Diagnostic actual hidden/visible components; anatomical locations unchanged. Not an exploded pose or a final character.')
rec={'scope':'Same approximate camera roster and actual source masks; crop observed upper skull/jaw/neck y25..308, generated views not ground truth; historical cases not fresh held views. Symmetric distances foreground silhouette vs source; segmentation mode explicitly identified. No tuning to these results.','frames':metric,'segmentation':'actual semantic ID render' if id_available else 'actual frozen clay screenshot foreground RGB vs flat background; delta>8/255, not semantic ID or exact pixel area','actualIDCaptureSHA256':sha(D/'actual-id.png') if id_available else None,'actualStaticSHA256':sha(D/'actual-static.png'),'actualSourceComparisonSHA256':sha(D/'actual-source-comparison.jpg')}
if not (D/'actual-featureid.png').exists():
 rec['actualFeatureIDCaptureSHA256']=None;rec['featureScope']='Not captured: later PHX snap Chromium launch failed process tracking twice after ordinary original captures were complete. Existing actual pose/isolated screenshots plus direct aperture topology receipt remain; no per-feature visible-pixel claim.'
 (D/'actual-visual-receipt.json').write_text(json.dumps(rec,indent=2)+'\n')
 print(json.dumps(rec,indent=2));raise SystemExit(0)
fi=np.asarray(open_rgb(D/'actual-featureid.png'));assert fi.shape==(5*H,3*W,3)
colors={'globe':[255,0,0],'teeth':[255,255,255],'tongue':[255,68,187],'cavity':[0,255,0]}
counts={}
for i,n in enumerate(['neutral','half','near','small','wide']):
 counts[n]={}
 for j,y in enumerate([0,35,-35]):
  tile=fi[i*H:(i+1)*H,j*W:(j+1)*W];counts[n][str(y)]={k:int(np.all(tile==v,axis=-1).sum())for k,v in colors.items()}
rec['actualFeatureIDCaptureSHA256']=sha(D/'actual-featureid.png');rec['actualFeaturePurePixelCounts']=counts;rec['featureScope']='Actual independent geometry depth-tested; antialias mixed-color pixels excluded, pixel counts are lower bounds. Real rendered closed globe visible pixels include all front/back surfaces; not iris color.'
(D/'actual-visual-receipt.json').write_text(json.dumps(rec,indent=2)+'\n')
print(json.dumps(rec,indent=2))
