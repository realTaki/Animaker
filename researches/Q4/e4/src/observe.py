"""Source-only measurements; no actual model coordinates or score read."""
import hashlib,json,os
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from scipy import ndimage as ndi
from scipy.interpolate import PchipInterpolator
D=Path(__file__).resolve().parent
S=Path(os.environ['E4_SHEET'])
N=Path(os.environ['E4_NEUTRAL_PNG'])
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(S)=='8cf3f94ed0ebe2c4ae75e23da8f1a736b56ccf53793a3b536bfdc0041c620c6a'
assert sha(N)=='dd6f4bc696e4890f7166c2ddd8c0daefdd25c383398091339b46d225e99b2ad5'
cfg=json.loads((D/'anchors.json').read_text()); neutral=np.asarray(Image.open(N).convert('RGB')); sheet=Image.open(S).convert('RGB')
T=np.linspace(0,1,11)
def similarity(a,b):
 a=np.asarray(a,float);b=np.asarray(b,float);ac=a-a.mean(0);bc=b-b.mean(0)
 U,s,V=np.linalg.svd(ac.T@bc);R=U@V;assert np.linalg.det(R)>0
 scale=s.sum()/np.sum(ac**2);M=scale*R;off=b.mean(0)-a.mean(0)@M
 return M,off
def measure(rgb,p):
 p=np.asarray(p,float);order=np.argsort(p[:,0]);curve=PchipInterpolator(p[order,0],p[order,1]);out=[]
 # For each fixed x station, median actual dark ink in narrow measured guide band.
 # No eye/lash sampling outside this band. x station endpoints are manual guide spans;
 # very thin tapered ends often have no dark pixel so retain guides only at t=0,1.
 for i,t in enumerate(T):
  x=p[0,0]+t*(p[-1,0]-p[0,0]);y=float(curve(x));ix=int(round(x));iy=int(round(y))
  crop=rgb[max(0,iy-5):iy+6,max(0,ix-2):ix+3].astype(float);lo=max(0,iy-5)
  # Weighted darkness has no color restriction, genuine dark ink only; crop within ±5.
  sel=(crop.max(2)<135)
  py,px=np.where(sel)
  out.append([float(x),float(np.median(py)+lo) if len(py)>=2 else y,int(len(py))])
 return np.asarray(out)
def skin(rgb):
 rgb=rgb.astype(float);m=(rgb[:,:,0]-rgb[:,:,1]>8)&(rgb[:,:,0]-rgb[:,:,2]>14)&(rgb[:,:,0]>145)
 a,n=ndi.label(m);k=np.bincount(a.ravel());k[0]=0
 return ndi.binary_fill_holes(a==k.argmax())
srcM=skin(neutral)
def skull_contour(mask,M,off):
 # Independent unregistered stable forehead edge: compare true visible mask at
 # common registered upper-head rows 90..224; not brows or landmarks.
 inv=np.linalg.inv(M);Y,X=np.indices(srcM.shape);p=np.stack([X,Y],-1);q=(p-off)@inv
 mapped=ndi.map_coordinates(mask.astype(np.uint8),[q[:,:,1],q[:,:,0]],order=0,mode='constant')>0
 rows=[]
 for y in range(90,225,10):
  a=np.flatnonzero(srcM[y]);b=np.flatnonzero(mapped[y])
  if len(a)>0 and len(b)>0:rows.append([int(y),int(a.min()),int(a.max()),int(b.min()),int(b.max())])
 return rows,float(np.mean([abs(z[1]-z[3])+abs(z[2]-z[4]) for z in rows])/2)
def trace(src,p):
 return np.array([measure(src,x) for x in p])
n=trace(neutral,cfg['neutral']['brow']);allrows=[];xs=cfg['sheetCuts']['x'];ys=cfg['sheetCuts']['y']
canvas=Image.new('RGB',(3*340,3*290),'#f6f4f0');draw=ImageDraw.Draw(canvas)
for i,p in enumerate(cfg['panels']):
 j,k=divmod(i,3);im=sheet.crop((xs[k],ys[j],xs[k+1],ys[j+1])).convert('RGB');rgb=np.asarray(im)
 M,o=similarity(p['stable'],cfg['neutral']['stable']);pred=np.asarray(p['stable'])@M+o;res=np.linalg.norm(pred-np.asarray(cfg['neutral']['stable']),axis=1);rot=float(np.degrees(np.arctan2(M[0,1],M[0,0])));pts=trace(rgb,p['brow']);p2=pts[:,:,:2]@M+o
 contour,err=skull_contour(skin(rgb),M,o)
 row={'id':p['id'],'M':M.tolist(),'offset':o.tolist(),'scale':float(np.linalg.norm(M[0])),'roll':rot,'stableErrorsPx':res.tolist(),'stableRmsPx':float(np.sqrt(np.mean(res**2))),'independentForeheadRows':contour,'foreheadEdgeMAEPx':err,'registrationEligible':bool(np.sqrt(np.mean(res**2))<=9 and abs(rot)<=5),'rawBrowSamples':pts.tolist(),'registeredBrowSamples':p2.tolist(),'sourceDeltaPx':(p2-n[:,:,:2]).tolist(),'eyeGapRegisteredPx':(np.array(p['eyeGap'])*np.linalg.norm(M[0])).tolist(),'mouthGapRegisteredPx':float(p['mouthGap']*np.linalg.norm(M[0]))}
 allrows.append(row)
 imd=ImageDraw.Draw(im); 
 for z in p['stable']:imd.ellipse((z[0]-3,z[1]-3,z[0]+3,z[1]+3),outline='#15cf9e',width=2)
 for eye in pts:
  for k2,(x,y,c) in enumerate(eye):
   color='#ff3939' if k2 in (1,5,9) else '#12c5ed'
   if c<2:color='#ffaf32'
   imd.ellipse((x-2,y-2,x+2,y+2),fill=color)
 im=im.crop((40,90,im.width-40,300));im.thumbnail((330,260));x=k*340;y=j*290
 canvas.paste(im,(x+(340-im.width)//2,y+20));draw.text((x+6,y+4),f'{p["id"]} stable RMS {row["stableRmsPx"]:.1f}px',fill='#182433');draw.text((x+6,y+268),f'forehead independent edge error {err:.1f}px',fill='#182433')
 print(row['id'],round(row['stableRmsPx'],2),round(err,2),np.round(np.asarray(row['sourceDeltaPx'])[:,[1,5,9],:],1).tolist(), 'counts',pts[:,:,2].astype(int).tolist())
canvas.save(D/'source-annotations.jpg',quality=93)
out={'scope':cfg['scope'],'t':T.tolist(),'neutralBrowSamples':n.tolist(),'neutralEyeGapPx':cfg['neutral']['eyeGap'],'neutralMouthGapPx':cfg['neutral']['mouthGap'],'panels':allrows,'sourceSha256':sha(N),'sheetSha256':sha(S),'protocolSha256':sha(D/'protocol.md'),'anchorSha256':sha(D/'anchors.json')}
(D/'observations.json').write_text(json.dumps(out,indent=2)+'\n')
