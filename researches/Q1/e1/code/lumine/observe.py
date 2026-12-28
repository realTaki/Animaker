"""Private real-render calibration diagnostic: image observations only.
No source geometry or camera truth inside feature extraction."""
import os
from pathlib import Path
import numpy as np,json,hashlib
from PIL import Image,ImageDraw
from scipy import ndimage as nd
D=Path(__file__).resolve().parent
S=Path(os.environ['ANIMAKER_Q1_INPUT_DIR']);G=Path(os.environ['ANIMAKER_Q1_GENERATED_DIR'])
def source():
 dense=json.load(open(S/'dense_face_bare_chain/dense-camera-receipt.json'));r=json.load(open(S/'camera-and-source-receipt.json'));base={}
 for v in dense['views']:
  y=v['yaw_deg'];f=v['observation_files'];base[str(y)]=dict(image=S/f['rgb']['file'],mask=S/f['mask']['file'],part=S/f['semantic_label']['file'],expectedSHA=f['rgb']['sha256'],role='validation'if y in [-55,-15,15,55]else 'library',truth=y)
 for v in r['groups']['held_yaw']['face_bare']:
  y=v['yaw_deg']
  if abs(y)<=90:
   f=v['files'];base[str(y)]=dict(image=S/f['image']['path'],mask=S/f['mask']['path'],visible=S/f['visible']['path'],expectedSHA=f['image']['sha256'],role='held',truth=y)
 return base
def actual_image(p):
 b=p['image'].read_bytes();assert hashlib.sha256(b).hexdigest()==p['expectedSHA'];return Image.open(p['image']).convert('RGB')
def mask_image(im):
 a=np.asarray(im,float);edge=np.concatenate([a[:4].reshape(-1,3),a[-4:].reshape(-1,3),a[:, :4].reshape(-1,3),a[:,-4:].reshape(-1,3)]);bg=np.median(edge,axis=0)
 raw=np.max(abs(a-bg),axis=2)>18;raw[0:3]=False;raw[-3:]=False;raw[:,:3]=False;raw[:,-3:]=False
 # Tile divider/labels not part of the connected physical object.
 lab,n=nd.label(raw,np.ones((3,3),bool));cnt=np.bincount(lab.ravel());cnt[0]=0;m=(lab==cnt.argmax());assert m.sum()>100
 # Remove only tiny mask holes caused by antialiasing/color thresholds, not
 # actual missing backfaces or generated interior/body openings.
 holes=nd.binary_fill_holes(m)&~m;ll,nn=nd.label(holes);counts=np.bincount(ll.ravel());counts[0]=10**9;m|=counts[ll]<9
 return m
def bounds(m):
 yy,xx=np.where(m);return [int(xx.min()),int(yy.min()),int(xx.max()),int(yy.max())]
def component_features(im,m,role,brows=None):
 a=np.asarray(im,float);g=a@[.299,.587,.114];x0,y0,x1,y1=bounds(m);H=y1-y0+1;yy,xx=np.indices(m.shape);z=(yy-y0)/H;upper=m&(z>.12)&(z<.26);median=float(np.median(g[upper]));interior=nd.distance_transform_edt(m)>max(1.5,H*.006)
 def parts(raw,wlo,whi,hlo,hhi,alo,ahi,elong=False):
  lab,n=nd.label(raw,np.ones((3,3),bool));out=[]
  for i in range(1,n+1):
   Y,X=np.where(lab==i);A=len(X);ww=X.max()-X.min()+1;hh=Y.max()-Y.min()+1
   if not alo*H*H<=A<=ahi*H*H or not wlo*H<=ww<=whi*H or not hlo*H<=hh<=hhi*H:continue
   if elong and ww/hh<1.6:continue
   if not elong and max(ww/hh,hh/ww)>5:continue
   out.append(dict(x=float(X.mean()),y=float(Y.mean()),width=int(ww),height=int(hh),area=A,bbox=[int(X.min()),int(Y.min()),int(X.max()),int(Y.max())],brightness=float(np.mean(g[Y,X]))))
  return out
 if role=='brow':
  raw=m&interior&(z>.26)&(z<.415)&(g<median*.50)
  obs=parts(raw,.018,.30,.002,.07,.000045,.009,True)
  return sorted(sorted(obs,key=lambda q:q['area'],reverse=True)[:2],key=lambda q:q['x'])
 # Use only the region below a real visible brow, not a camera-predicted eye
 # coordinate. Ear/cheek/side shading elsewhere is not an eye observation.
 # This is an observed dark ocular region; the bounding box can include lash
 # or lid material and therefore is not an exact iris mesh measurement.
 out=[]
 for B in (brows or []):
  xb=B['x'];yb=B['y'];roi=m&interior&(abs(xx-xb)<H*.10)&(yy>yb+H*.067)&(yy<yb+H*.205)
  if roi.sum()<12:continue
  thr=min(median*.77,float(np.quantile(g[roi],.42))+1.5)
  p=parts(roi&(g<thr),.009,.20,.021,.174,.00035,.027)
  p=[q for q in p if q['y']>yb+H*.080 and q['y']<yb+H*.190]
  if not p:continue
  best=min(p,key=lambda q:np.linalg.norm([(q['x']-xb)/H,(q['y']-yb)/H-.143])-.017*np.sqrt(q['area'])/H)
  if any(np.hypot(best['x']-u['x'],best['y']-u['y'])<H*.025 for u in out):continue
  out.append(best)
 return sorted(out,key=lambda q:q['x'])
def observe(im,frontalH):
 m=mask_image(im);b=bounds(m);h=b[3]-b[1]+1;center=(b[0]+b[2])/2
 # The same one cohort-wide scale from its original frontal mask. Top/outer
 # silhouette center translation are image-framing gauges. No individual eye/
 # face edits, per-view rescaling, or camera-dependent geometry.
 features={}
 for kind in ['brow','pupil']:
  k=component_features(im,m,kind,features.get('brow'))
  for r in k:r['normalized']=[(r['x']-center)/frontalH,(r['y']-b[1])/frontalH,r['width']/frontalH,r['height']/frontalH]
  features[kind]=k
 ys=np.arange(.04,1.,.025);profile=[]
 for y in ys:
  j=int(round(b[1]+frontalH*y));xx=np.flatnonzero(m[j])if 0<=j<m.shape[0]else []
  profile.append([(xx[0]-center)/frontalH,(xx[-1]-center)/frontalH]if len(xx)>1 else None)
 return dict(bounds=b,maskArea=int(m.sum()),heightNormalized=h/frontalH,profileY=ys.tolist(),profile=profile,features=features,frontalHeight=frontalH),m
def draw(im,obs,mask):
 a=im.copy();d=ImageDraw.Draw(a)
 for nm,v in obs['features'].items():
  col='#00e2dc'if nm=='pupil'else '#f7a141'
  for r in v:d.rectangle(r['bbox'],outline=col,width=2);x,y=r['x'],r['y'];d.ellipse([x-2,y-2,x+2,y+2],fill=col)
 return a
if __name__=='__main__':
 # Audit extraction on actual LIBRARY only before held metrics. Source
 # semantic IDs may evaluate observation consistency, never become marker
 # target camera supervision or generated input.
 base=source();fh=bounds(mask_image(actual_image(base['0'])));H=fh[3]-fh[1]+1;rows={};audit=[];frames=[-85,-65,-45,-25,0,25,45,65,85];ims={};metrics=[]
 for y,p in base.items():
  if p['role']!='library':continue
  im=actual_image(p);o,m=observe(im,H);truth=np.asarray(Image.open(p['mask']))>0;assert truth.shape==m.shape;ious=(m&truth).sum()/max(1,(m|truth).sum());o.update(yaw=p['truth'],maskIoU=float(ious),role=p['role'])
  part=np.asarray(Image.open(p['part']));row={}
  for k,labid in [('pupil',5),('brow',3)]:
   ee=[]
   for r in o['features'][k]:
    x0,y0,x1,y1=r['bbox'];sub=part[y0:y1+1,x0:x1+1];ee.append(float(np.mean(sub==labid)))
   row[k]=ee
  o['actualPartBBoxPurity']=row;rows[y]=o
  if p['truth']in frames:ims[p['truth']]=draw(im,o,m)
 board=Image.new('RGB',(len(ims)*143,173),'#26323d');dr=ImageDraw.Draw(board)
 for j,y in enumerate(sorted(ims)):
  im=ims[y].crop((115,115,510,515));board.paste(im.resize((143,145),Image.Resampling.LANCZOS),(j*143,27));z=rows[str(y)];dr.text((j*143+4,3),f'{y:+d}deg actual',fill='white');dr.text((j*143+4,15),f'I{len(z["features"]["pupil"])} B{len(z["features"]["brow"])}',fill='#a5c9c7')
 board.save(D/'actual-library-feature-audit.jpg',quality=95)
 (D/'library-observations.json').write_text(json.dumps(rows,indent=1))
 print('frontHeight',H,'library',len(rows),'mask IoU min',min(r['maskIoU']for r in rows.values()))
 print([(y,[len(q['features'][k])for k in ['pupil','brow']],{k:np.round(q['actualPartBBoxPurity'][k],2).tolist()for k in ['pupil','brow']})for y,q in rows.items()])
