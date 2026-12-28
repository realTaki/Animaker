"""Actual source and same-camera real ordinary GLB color/semantic renders."""
from pathlib import Path
import os,json,hashlib
import numpy as np
from PIL import Image,ImageDraw,ImageFont
D=Path(__file__).parent;R=Path(os.environ['E3_REPO'])
obs=json.loads((D/'source-observations.json').read_text());result={}
# Show source and real ordinary model same common pixels-per-figure-height.
# Keep both roles in one four-row comparison.
CW,CH=186,286
static=Image.new('RGB',(6*CW,4*(CH+24)+28),'#f5f3ee');dr=ImageDraw.Draw(static)
dr.text((6,7),'Q9/e3 real wide wrap panels | Source / native / two borders / two borders + folds (same skinning and mesh budget)',fill='#182433')
proof=Image.new('RGB',(6*CW,4*(180+24)+28),'#f5f3ee');pd=ImageDraw.Draw(proof);pd.text((6,7),'Measured visible coat tail: source red / true selected-panel boundary cyan. Cyan boundary comes from actual rendered semantic ID; ordinary color shown.',fill='#182433')
motion=Image.new('RGB',(6*CW,3*(CH+24)+28),'#f5f3ee');md=ImageDraw.Draw(motion)
md.text((6,7),'Actual ordinary posed full roles; Willow crouch is fixed diagnostic bone stress, not native authored animation.',fill='#182433')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
for c,role in enumerate(['pilot','willow']):
 s=obs[role];im=Image.open(D/f'{role}-actual.png').convert('RGB');rec=json.loads((D/f'{role}-actual.png.json').read_text());W,H=rec['size'];source=Image.open(R/f'tasks/{role}/inputs/views/body/full-body-four-view.png').convert('RGB').resize(tuple(s['imageSize']),Image.Resampling.LANCZOS);rows={}
 assert rec['arms'][0]['arm']=='A'
 def crop(j,k):return im.crop((k*W,j*H,(k+1)*W,(j+1)*H))
 def tile(a,h=CH):return a.resize((int(W*h/H),h),Image.Resampling.LANCZOS)
 def put(canvas,a,x,y,h=CH):a=tile(a,h);canvas.paste(a,(x+(CW-a.width)//2,y))
 for i,v in enumerate(s['views']):
  dx=v['ankleX']-W/2;dy=v['soleY']-s['views'][0]['soleY'];cropbox=v['crop'];pad=(197,197,201) if role=='pilot' else (242,231,211);src=source.crop(tuple(cropbox)).transform((W,H),Image.Transform.AFFINE,(1,0,dx-cropbox[0],0,1,dy-cropbox[1]),Image.Resampling.BICUBIC,fillcolor=pad)
  # Align by ankle & sole only. Source and rendered model use same
  # common front-H scale, no per-view coat fit.
  x=(c*3+i)*CW;y=28;dr.text((x+5,y),f'{role} {v["yaw"]:+d}° source',fill='#182433');put(static,src,x,y+16)
  a=src.copy();ad=ImageDraw.Draw(a)
  for p in v['points']:
   if p['eligible']:ad.ellipse((p['observedX']-dx-2,p['y']-dy-2,p['observedX']-dx+2,p['y']-dy+2),fill='#ed2646')
  # Local interesting area: source garment from hip to hem, full width.
  cropY=(int(H*.38),int(H*.85));z=a.crop((0,cropY[0],W,cropY[1]));z.thumbnail((CW,180));pd.text((x+5,28),f'{role} {v["yaw"]:+d}° source',fill='#182433');proof.paste(z,(x+(CW-z.width)//2,44))
  for j,arm in enumerate(['A','B','C']):
   color=crop(j,i);id0=np.asarray(crop(j,i+3)).astype(int);mask=(id0[:,:,0]>140)&(id0[:,:,0]>id0[:,:,1]+55)&(id0[:,:,0]>id0[:,:,2]+55);rr=[];errs=[];pts=[]
   for p in v['points']:
    if not p['eligible']:continue
    yy=int(round(p['y']-dy));xx=np.flatnonzero(mask[yy]) if 0<=yy<H else np.array([])
    v0=float((xx.max() if v['edge']=='right' else xx.min())+dx) if len(xx) else None
    er=abs(v0-p['observedX']) if v0 is not None else s['figureHeightPx']*.10
    rr.append({'sourceY':p['y'],'sourceX':p['observedX'],'actualVisibleX':v0,'absoluteErrorPx':float(er),'missing':v0 is None});errs.append(er);pts.append((p,v0))
   rows.setdefault(arm,[]).append({'yaw':v['yaw'],'observedRows':len(rr),'missingRows':sum(x['missing'] for x in rr),'MAEPx':float(np.mean(errs)),'rows':rr})
   y=28+(j+1)*(CH+24);dr.text((x+5,y),f'{role} {v["yaw"]:+d}° {arm}  {np.mean(errs):.1f}px',fill='#182433');put(static,color,x,y+16)
   z=color.copy();zd=ImageDraw.Draw(z)
   for p,v0 in pts:
    xx=p['observedX']-dx;yy=p['y']-dy;zd.ellipse((xx-2,yy-2,xx+2,yy+2),fill='#ed2646')
    if v0 is not None:
     a=v0-dx;zd.ellipse((a-2,yy-2,a+2,yy+2),fill='#11cfd3');zd.line((xx,yy,a,yy),fill='#f5a54d',width=1)
   z=z.crop((0,cropY[0],W,cropY[1]));z.thumbnail((CW,180));y=28+(j+1)*(180+24);pd.text((x+5,y),f'{role} {arm} {np.mean(errs):.1f}px',fill='#182433');proof.paste(z,(x+(CW-z.width)//2,y+16))
 for k,name in enumerate(['step','raised','crouch']):
  x=(c*3+k)*CW
  for j,arm in enumerate(['A','B','C']):
   y=28+j*(CH+24);md.text((x+5,y),f'{role} {arm} {name}',fill='#182433');put(motion,crop(j,k+6),x,y+16)
 result[role]={'scope':'Nominal original generated source directions, fixed front scale and per-view ankle/sole offsets only. True selected physical panel visible ID, not full garment segmentation. Missing rows fixed 0.1 figure height penalty.','referenceHeightPx':s['figureHeightPx'],'APlusTolerancePx':.005*s['figureHeightPx'],'actualSha256':sha(D/f'{role}-actual.png'),'rows':rows,'metric':{a:{'allMAE':float(np.mean([q['absoluteErrorPx'] for v in x for q in v['rows']])),'heldMAE':float(np.mean([q['absoluteErrorPx'] for v in x[1:] for q in v['rows']])),'missingRows':sum(v['missingRows'] for v in x)} for a,x in rows.items()}}
 for a in ['B','C']:result[role]['metric'][a]['heldGate']=result[role]['metric'][a]['heldMAE']<=result[role]['metric']['A']['heldMAE']+result[role]['APlusTolerancePx'] and result[role]['metric'][a]['missingRows']<=result[role]['metric']['A']['missingRows']
static.save(D/'actual-static-comparison.jpg',quality=93);proof.save(D/'actual-contour-board.jpg',quality=94);motion.save(D/'actual-posed-comparison.jpg',quality=93)
(D/'visual-receipt.json').write_text(json.dumps({'roles':result,'figures':{p:sha(D/p)for p in ['actual-static-comparison.jpg','actual-contour-board.jpg','actual-posed-comparison.jpg']}},indent=2)+'\n')
for role,r in result.items():print(role,r['metric'])
