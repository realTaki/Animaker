"""Neutral-only actual native middle distal tip chart/visibility qualification. No target fields."""
from pathlib import Path
import sys,json,time,resource
S=Path(__file__).resolve().parent;R=S.parents[1];sys.path.insert(0,str(R))
from native_body import *
S=Path(__file__).resolve().parent
from PIL import ImageDraw
g=load(raw(),False);assert not g['truth'];P,F=g['P'],g['T'];x,y,z=P.T;w=g['nativeWeights']['MiddleDistal_L'];print('native distal w≥.25',int((w>.25).sum()))
D=(w>.25)&(x>.632);C=D&(x>.640);O=(w>.10)&(x>.624);sel=O[F].any(1)&(x[F].min(1)>.620)
print('native local/core and observed T',int(D.sum()),int(C.sum()),int(D[F].any(1).sum()),int(C[F].any(1).sum()),int(sel.sum()))
print('actual distal local min/mean/max w',float(w[D].min()),float(w[D].mean()),float(w[D].max()))
print('actual observed face P bounds',P[F[sel]].min((0,1)).tolist(),P[F[sel]].max((0,1)).tolist(),'actual local x,y,z',P[D].min(0).tolist(),P[D].max(0).tolist())
print('neutral source terminal cross-section geometry rows', sorted(np.unique(np.round(x[D],4)).tolist()))
center=(.6395,1.1144,-.00475);span=.040;N=768;px=span/N
SAMPLES={'top':[-.00775,-.00625,-.00475,-.00325,-.00175],'profile':[1.1119,1.11315,1.1144,1.11565,1.1169]}
obs={};ims={}
for name,k in [('top',(0,90)),('profile',(0,0))]:
 cam=Camera(center,span,*k,(N,N));h,b,d=raster(cam(P),F[sel],cam.size,one_sided=False);m=h>=0
 rr=[]
 for v in SAMPLES[name]:
  pos=(v-center[2])/px+N/2 if name=='top' else -(v-center[1])/px+N/2
  i=int(round(pos-.5));xs=np.flatnonzero(m[i]);good=len(xs)>25 and xs[-1]<N-3 and np.all(np.diff(xs)==1)
  xval=center[0]+(xs[-1]+.5-N/2)*px if len(xs)else None
  rr.append({'nominalCoordinateM':v,'row':i,'actualCoordM':float(center[2]+(i+.5-N/2)*px if name=='top' else center[1]-(i+.5-N/2)*px),'actualRunPx':None if len(xs)==0 else [int(xs[0]),int(xs[-1])],'qualified':bool(good),'distalXM':xval})
 ss=[]
 for xx in (.6385,.6415):
  j=int(round(N/2+(xx-center[0])/px-.5));ys=np.flatnonzero(m[:,j]);good=len(ys)>20 and ys[0]>2 and ys[-1]<N-3 and np.all(np.diff(ys)==1)
  ss.append({'nominalX_M':xx,'actualColumn':j,'actualX_M':float(center[0]+(j+.5-N/2)*px),'actualBoundRows':None if len(ys)==0 else [int(ys[0]),int(ys[-1])],'qualified':bool(good)})
 im=Image.fromarray(clay(P,F[sel],h,cam));d0=ImageDraw.Draw(im)
 for a in rr:
  i=a['row'];d0.line((0,i,N-1,i),fill='#c7d4e0',width=1)
  if a['actualRunPx']:
   j=a['actualRunPx'][1];d0.ellipse((j-4,i-4,j+4,i+4),outline='#d01c6b',width=2)
 for a in ss:
  j=a['actualColumn'];d0.line((j,0,j,N-1),fill='#25b2d0',width=1)
 im.save(S/f'actual-middle-tip-{name}.png');ims[name]=im;obs[name]={'camera':cam.describe(),'terminalRows':rr,'widthHeightAtAxialStations':ss,'qualifies':all(x['qualified']for x in rr+ss)}
 print(name,obs[name])
b=Image.new('RGB',(1024,542),'#eaf0f5');dr=ImageDraw.Draw(b)
for i,k in enumerate(('top','profile')):
 b.paste(ims[k].resize((512,512)),(i*512,30));dr.text((i*512+8,8),f'Actual neutral {k} | magenta distal supports',fill='#263746')
b.save(S/'actual-neutral-middle-tip-chart.jpg',quality=92)
r={'sourceFBXSHA':sha(raw()),'neutralOnly':True,'actualLocalV':int(D.sum()),'actualCoreV':int(C.sum()),'actualLocalIncidentT':int(D[F].any(1).sum()),'actualCoreIncidentT':int(C[F].any(1).sum()),'actualObservedT':int(sel.sum()),'actualLocalWeightRange':[float(w[D].min()),float(w[D].max())],'sourceKnownNativeRegion':'MiddleDistal_L original neutral joint support','actualObservations':obs,'qualified':all(v['qualifies']for v in obs.values()) and bool(D.sum()>=25 and C.sum()>=15),'actualBoardSHA':hf(S/'actual-neutral-middle-tip-chart.jpg'),'processMaxRSSKiB':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
wr(S/'tip-neutral-qualification.json',r);print('qualification',r['qualified'],hf(S/'tip-neutral-qualification.json'))
