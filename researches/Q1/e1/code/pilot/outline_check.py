"""Source-only independent silhouette-support check. New camera fitted only
from tracked ink marks. No role mesh and no 3D shape tuning. For each known
raw-Y row, intersect all TRAIN observed silhouette strips exactly in XZ,
then project those convex occupancy sections to held source angles.
A visual hull tests silhouettes, NOT concave internal face anatomy."""
import os
from pathlib import Path
import json,csv,hashlib
import numpy as np
from scipy import ndimage as nd
from PIL import Image,ImageDraw
D=Path(__file__).resolve().parent;S=Path(os.environ['ANIMAKER_Q1_INPUT_DIR']);P=json.load(open(S/'bare-frame-poses.json'))['frames'];J=json.load(open(D/'actual-calibration-receipt.json'));R={int(r['frame']):r for r in csv.DictReader(open(S/'bare-selected.csv'))};train=J['train'];held=J['held'];ys=np.arange(184,686,2)
# Exact same row masks as earlier project source; no adjustment to target
# appearance or pose to favor one model. Known foreground outside garment.
obs={}
for f in R:
 im=np.asarray(Image.open(S/'full-res'/f'{f:03d}.png').convert('RGB'),float)[140:709]
 bg=np.median(np.concatenate([im[:,12:52],im[:,-52:-12]],axis=1),axis=1);raw=np.max(abs(im-bg[:,None,:]),2)>19
 m,n=nd.label(nd.binary_closing(raw,np.ones((3,3),bool)),np.ones((3,3),bool));fg=nd.binary_fill_holes(m==(np.bincount(m.ravel())[1:].argmax()+1))
 y=np.arange(140,709)[:,None];a,b,c=im.transpose(2,0,1);garment=fg&(y>=645)&((a<145)|((a-b<5)&(a-c<8)));valid=~nd.binary_dilation(garment,iterations=2)
 bd=[]
 for y0 in ys:
  row=y0-140;x=np.flatnonzero(fg[row]);q=[None,None]
  if len(x)>=3:
   if valid[row,x[0]]:q[0]=float(x[0]-360)
   if valid[row,x[-1]]:q[1]=float(x[-1]-360)
  bd.append(q)
 obs[f]=bd
def cut(poly,n,upper):
 """One exact common halfspace intersection. No grid sampling / role shape."""
 if len(poly)==0:return poly
 q=poly@n-upper;out=[]
 for k,v in enumerate(poly):
  j=(k+1)%len(poly);w=poly[j];a=q[k];b=q[j]
  if a<=0:out.append(v)
  if (a<=0)!=(b<=0):out.append(v+(w-v)*a/(a-b))
 return np.asarray(out)
def run(delta):
 angles=np.array([p['yaw']for p in P])+delta;at=np.deg2rad(angles);Q=np.c_[np.cos(at),-np.sin(at)];polys=[];failed=[]
 for k,y in enumerate(ys):
  p=np.array([[-320,-320],[320,-320],[320,320],[-320,320]],float)
  for f in train:
   lo,hi=obs[f][k]
   if lo is not None:p=cut(p,-Q[f],-lo)
   if hi is not None:p=cut(p,Q[f],hi)
  if len(p)<3:failed.append(int(y));polys.append(None)
  else:polys.append(p)
 out={}
 for f in R:
  rows=[]
  for k,y in enumerate(ys):
   p=polys[k]
   if p is None:continue
   proj=p@Q[f];lo,hi=proj.min(),proj.max();src=obs[f][k]
   for side,s,v in [(-1,src[0],lo),(1,src[1],hi)]:
    if s is not None:rows.append([int(y),side,float(s),float(v),float(v-s)])
  out[f]=rows
 return dict(pred=out,emptySections=failed,summary=None,polys=polys)
old=run(np.zeros(len(P)));new=run(np.array(J['models']['smoothYaw']['yawDeltaByFrame']))
def summarize(a,b):
 vals={}
 for name,low,high in [('calvaria',187,430),('orbit-ear',431,550),('lower-jaw-nape',551,680),('visible-upper-neck',681,685),('all',184,685)]:
  vals[name]={}
  for split,fs in [('train',train),('held',held)]:
   err=[[],[]];frame=[]
   for f in fs:
    aa={(o[0],o[1]):o[4]for o in a['pred'][f] if low<=o[0]<=high};bb={(o[0],o[1]):o[4]for o in b['pred'][f]if low<=o[0]<=high};keys=sorted(aa.keys()&bb.keys());x=np.abs([aa[k]for k in keys]);y=np.abs([bb[k]for k in keys])
    if len(x):err[0].append(x.mean());err[1].append(y.mean());frame.append([f,len(x),float(x.mean()),float(y.mean())])
   vals[name][split]=dict(oldMean=float(np.mean(err[0])) if len(err[0]) else None,newMean=float(np.mean(err[1])) if len(err[1]) else None,frames=frame,observable=bool(frame))
 return vals
out=dict(note='Independent actual silhouette strips; camera fit did not use them. Both old and new use identical 32fit /10 angle reserve, one yaw each view; convex visual hull sections can only test the support envelope, and strict intersections may lose inconsistent source points. Yaw-only candidate (fixed roll/pitch), no source mesh and no role geometry.',oldEmptyRows=old['emptySections'],newEmptyRows=new['emptySections'],scores=summarize(old,new),old=old['pred'],new=new['pred'])
(D/'outline-only-independent-receipt.json').write_text(json.dumps(out,separators=(',',':')))
print('empty rows',old['emptySections'],new['emptySections'])
print({k:{r:[round(v['oldMean'],3),round(v['newMean'],3)]if v['observable']else None for r,v in x.items()}for k,x in out['scores'].items()},flush=True)
# Overlay the two training-derived visual-hull support envelopes on held source
# pixels. Show same raw row evidence, no fitted camera or local warping.
fs=held;w,h=173,202;board=Image.new('RGB',(5*w,2*(h+29)),'#283a48');dr=ImageDraw.Draw(board)
for j,f in enumerate(fs):
 im=Image.open(S/'full-res'/f'{f:03d}.png').convert('RGB');d=ImageDraw.Draw(im)
 for arr,color in [(old['pred'][f], '#b85d09'),(new['pred'][f], '#04b9d5')]:
  for y,sg,s,p,_ in arr:d.point((round(p+360),y),fill=color)
 x=j%5*w;y=j//5*(h+29);dr.text((x+4,y+2),f'f{f:03d} {R[f]["yaw"]} deg',fill='white')
 dr.text((x+4,y+15),'orange old / cyan new',fill='#b9d8e8');board.paste(im.crop((120,155,600,710)).resize((w,h),Image.Resampling.LANCZOS),(x,y+29))
board.save(D/'held-visual-hull-edges.jpg',quality=93)

# Conditional observation-error envelope: perturb held/fit view angle inside
# its previously recorded heuristic uncertainty, with ONE unchanged source-only
# training envelope. This is not statistical coverage or an absolute surface
# error bound; all training camera uncertainty remains unmodeled here.
per=[];forold=J['models']['prior']['actualReprojections'];fornew=J['models']['smoothYaw']['actualReprojections'];sens=J['sensitivity'];oldmean={f:np.mean(np.abs(np.array(rows)[:,4])) for f,rows in old['pred'].items() if rows};newmean={f:np.mean(np.abs(np.array(rows)[:,4])) for f,rows in new['pred'].items()if rows}
for f in R:
 a=P[f]['yaw'];u=P[f]['uncertainty_deg'];ang=np.radians(np.linspace(a-u,a+u,21));dirs=np.c_[np.cos(ang),-np.sin(ang)];sh=[];inside=[]
 for k,y in enumerate(ys):
  p=old['polys'][k]
  if p is None:continue
  support=p@dirs.T;lo=support.min(0);hi=support.max(0)
  for side,arr,src in [(-1,lo,obs[f][k][0]),(1,hi,obs[f][k][1])]:
   if src is None:continue
   base=arr[len(arr)//2];envelope=float(np.max(abs(arr-base)));sh.append(envelope);inside.append(float(np.min(arr)-.5<=src<=np.max(arr)+.5))
 cm=[x for x in forold if x['frame']==f and x['markerRole']=='camera'];ck=[x for x in forold if x['frame']==f and x['markerRole']=='score'];cn=[x for x in fornew if x['frame']==f and x['markerRole']=='score'];groups=sorted(set(x['className']for x in cm));d=[s['yawDeltaByFrame'][f]for s in sens]
 per.append(dict(frame=f,role=R[f]['role'],priorYaw=a,priorAngleUncertaintyHeuristicDeg=u,yawOnlyDelta=J['models']['smoothYaw']['yawDeltaByFrame'][f],axisFitLeaveGroupYawDeltaInterval=[min(d),max(d)],cameraMarkerCount=len(cm),supportGroups=groups,scoreMarkerCount=len(ck),scoreMarkerOldPx=float(np.mean([x['errorPx']for x in ck]))if ck else None,scoreMarkerNewPx=float(np.mean([x['errorPx']for x in cn]))if cn else None,independentPoseWellSupported=len(cm)>=7 and len(groups)>=2,oldHullActualMeanAbsPx=float(oldmean[f])if f in oldmean else None,newHullActualMeanAbsPx=float(newmean[f])if f in newmean else None,conditionalYawContourShiftMedianP90Px=[float(np.median(sh)),float(np.quantile(sh,.9))]if sh else None,actualSourceWithinConditionalYawEnvelopeFraction=float(np.mean(inside))if inside else None))
(D/'per-view-observability.json').write_text(json.dumps(dict(note='Old uncertainty is heuristic, not a CI. Conditional view-angle perturbations use old training silhouettes and a fixed hull, no shape fit; these are 2D support sensitivity, not absolute surface error bounds. Source marker anatomical uncertainty and track drift not fully separated. Near side/back if only one marker cluster, numerical rank does not establish independent camera observability.',views=per),indent=1))
for a in per:
 if a['role']=='holdout':print(a['frame'],a['priorYaw'],a['priorAngleUncertaintyHeuristicDeg'],a['supportGroups'],a['cameraMarkerCount'],np.round(a['conditionalYawContourShiftMedianP90Px'],2),round(a['actualSourceWithinConditionalYawEnvelopeFraction'],2),flush=True)
