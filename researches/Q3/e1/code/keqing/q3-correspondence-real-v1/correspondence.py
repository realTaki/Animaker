"""Image-only correspondence procedures: no source geometry, ID, depth, or held IO."""
from pathlib import Path
import json,sys
import numpy as np
from PIL import Image
from scipy import ndimage
from photometry import SIZE,SC,TRAIN,HELD,camera
D=Path(__file__).parent
ROWS=[46,54,62,72,84,104,130,160,200,260,320]
YS={r:(SIZE/2-(r+.5))/SC for r in ROWS}
def load():
 meta=json.loads((D/'train/cameras.json').read_text())
 assert meta['angles']==[list(g) for g in TRAIN] and meta['queryRows']==ROWS
 cams=np.array(meta['cameras'])
 masks=np.stack([np.asarray(Image.open(D/f'train/mask-{i:02}.png'))>0 for i in range(len(TRAIN))])
 return cams,masks
def project(P,cam):
 q=np.asarray(P)@cam.T
 return np.asarray(q[..., :2])*[SC,-SC]+SIZE/2
def regions(y,cams,signed,grid):
 P=np.c_[grid[:,0],np.full(len(grid),y),grid[:,1]]
 # EDT interpolation over pixel-centred samples; require nonnegative signed distance in every train mask.
 keep=np.ones(len(P),bool)
 for cam,im in zip(cams,signed):
  uv=project(P,cam)-.5
  q=ndimage.map_coordinates(im,[uv[:,1],uv[:,0]],order=1,mode='constant',cval=-1)
  keep&=q>=0.
 gs=int(np.sqrt(len(grid)));lab,n=ndimage.label(keep.reshape(gs,gs),structure=np.array([[0,1,0],[1,1,1],[0,1,0]]))
 parts=[]
 for k in range(1,n+1):
  ids=np.flatnonzero(lab.ravel()==k)
  if len(ids)>=4:
   parts.append(dict(ids=ids,center=grid[ids].mean(0),label=None))
 return parts
def A(cams,masks):
 signed=[ndimage.distance_transform_edt(m)-ndimage.distance_transform_edt(~m) for m in masks]
 # World-grid extent ±126mm, shared across all heights, actual step 1.8mm.
 axis=np.arange(-70,71)*.0018
 X,Z=np.meshgrid(axis,axis,indexing='ij');grid=np.c_[X.ravel(),Z.ravel()]
 yr=np.unique(np.round(np.r_[np.arange(YS[ROWS[0]],YS[ROWS[-1]]-1.e-10,-.002),list(YS.values())],12))[::-1]
 query={round(v,12):k for k,v in YS.items()}
 prev=[];prevy=None;points=[];trace=[];rootCount=0;roots=[]
 for ii,y in enumerate(yr):
  parts=regions(float(y),cams,signed,grid)
  if ii==0:
   sel=sorted(sorted(parts,key=lambda p:-len(p['ids']))[:4],key=lambda p:tuple(p['center']))
   rootCount=len(sel)
   for k,p in enumerate(sel):
    p['label']=f'A{k}';roots.append([p['label'],*p['center'].tolist(),len(p['ids'])])
  else:
   # Conservative full predecessor graph, including previously unlabeled components.
   # Match only unique adjacency in both directions; discard a label forever on merge, split or loss.
   adjacency=[[j for j,b in enumerate(parts) if np.intersect1d(a['ids'],b['ids'],assume_unique=True).size or np.linalg.norm(a['center']-b['center'])<=max(.006,3*abs(y-prevy))] for a in prev]
   for i,a in enumerate(prev):
    if a['label'] is not None and len(adjacency[i])==1:
     j=adjacency[i][0]
     if sum(j in aa for aa in adjacency)==1:parts[j]['label']=a['label']
  trace.append({'y':float(y),'numRegions':len(parts),'labels':[p['label'] for p in parts if p['label'] is not None]})
  r=query.get(round(float(y),12))
  if r is not None:
   for p in parts:
    if p['label'] is not None:points.append({'label':p['label'],'row':r,'xyz':[float(p['center'][0]),YS[r],float(p['center'][1])],'cells':len(p['ids'])})
  prev=parts;prevy=float(y)
 claims=[]
 for pp in points:
  for vi,cam in enumerate(cams[:6]):
   x=int(np.floor(project(pp['xyz'],cam)[0]));y=pp['row']
   c=[k for k in range(max(0,x-2),min(SIZE,x+3)) if masks[vi,y,k]]
   if c:
    xx=min(c,key=lambda k:(abs(x-k),k));claims.append({'view':vi,'row':y,'label':pp['label'],'x':xx,'projectedX':x,'snapPx':abs(x-xx)})
 return dict(labels=[f'A{k}'for k in range(rootCount)],rootCount=rootCount,roots=roots,points=points,claims=claims,trace=trace)
def B(cams,masks):
 a=json.loads((D/'annotation/marks.json').read_text())
 assert a['rows']==ROWS and a['labels']==['M','X','L','R']
 claims=[];points=[];trace=[]
 for v in a['marks']:
  vi=v['view']
  assert 0<=vi<6
  for rr,d in v['rows'].items():
   r=int(rr)
   for label,x in d.items():
    if x is None:continue
    assert type(x)==int and 0<=x<SIZE and masks[vi,r,x]
    claims.append({'view':vi,'row':r,'label':label,'x':x})
 def calculate(c):
  W=np.array([cams[rec['view'],0,[0,2]] for rec in c]);u=np.array([(rec['x']+.5-SIZE/2)/SC for rec in c])
  b=np.linalg.lstsq(W,u,rcond=None)[0];res=(W@b-u)*SC;rank=int(np.linalg.matrix_rank(W));cond=float(np.linalg.cond(W))
  rms=float(np.sqrt(np.mean(res**2)));mx=float(np.max(np.abs(res)))
  good=rank==2 and cond<=5 and rms<=3 and mx<=5
  return good,b,res,rank,cond,rms,mx
 for label in a['labels']:
  for r in ROWS:
   c=[t for t in claims if t['label']==label and t['row']==r];original=c[:];removed=None
   record={'label':label,'row':r,'claimedViews':[v['view']for v in c]}
   if len(c)<3:
    trace.append({**record,'status':'fewer-than-3'});continue
   good,b,res,rank,cond,rms,mx=calculate(c)
   if not good and len(c)>=5:
    at=int(np.argmax(np.abs(res)));s=c[:at]+c[at+1:]
    ng,nb,nr,nrank,ncond,nrms,nmx=calculate(s)
    if ng:removed=c[at];c=s;good,b,res,rank,cond,rms,mx=ng,nb,nr,nrank,ncond,nrms,nmx
   stats={**record,'rank':rank,'cond':cond,'rmsPx':rms,'maxResidualPx':mx,'usedViews':[v['view']for v in c],'removedView':None if removed is None else removed['view']}
   trace.append({**stats,'status':'accepted' if good else 'inconsistent'})
   if good:points.append({'label':label,'row':r,'xyz':[float(b[0]),YS[r],float(b[1])],'rmsPx':rms,'maxResidualPx':mx,'usedViews':[v['view']for v in c],'removedView':stats['removedView']})
 assert len(claims)==a['claimed']
 return dict(labels=a['labels'],rootCount=4,claims=claims,points=points,trace=trace,manualEffort=a['effort'],manualStartedUTCUpperBound=a['manualStartedUTCUpperBound'],manualFinishedUTC=a['manualFinishedUTC'])
if __name__=='__main__':
 cams,ms=load();a=A(cams,ms);b=B(cams,ms)
 for k,data in [('A',a),('B',b)]:
  (D/f'candidate/{k}.json').write_text(json.dumps(data,indent=1,allow_nan=False))
  print(k,'declared',data['rootCount'],'claims',len(data['claims']),'triangulated/diagnostic points',len(data['points']))
