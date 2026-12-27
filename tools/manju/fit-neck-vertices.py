"""Directly sculpt selected low-poly vertex slots under the SAME cameras.
The base explicit mesh is subdivided by linear Catmull-Clark weights. The
optimizer moves actual mirrored XYZ vertices, not a role generator or
camera-specific morph. Only visible skin lower contours are measured.
"""
import argparse,json,io,subprocess as sp
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix,csr_matrix
from scipy import ndimage
from PIL import Image
p=argparse.ArgumentParser();p.add_argument('mesh',type=Path);p.add_argument('video',type=Path);p.add_argument('fit',type=Path);p.add_argument('out',type=Path);p.add_argument('--evals',type=int,default=24);a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True)
seed=json.loads(a.mesh.read_text());P=np.asarray(seed['vertices']);F=seed['faces'];N=seed['mirroredAngularSlots'];cal=json.loads(a.fit.read_text())
pose=cal['common_pose_fitted'];views=cal['cage_fit']+cal['cage_holdout']
roll,pitch=np.deg2rad([pose['roll_deg'],pose['pitch_deg']]);scale=pose['scale'];c,s=np.cos(roll),np.sin(roll);cp,ss=np.cos(pitch),np.sin(pitch)
R=np.array([[c,-s,0],[s,c,0],[0,0,1]])@np.array([[1,0,0],[0,cp,-ss],[0,ss,cp]])
def ccmap(n,F):
 ed={};vf=[[] for _ in range(n)];ve=[[] for _ in range(n)]
 for j,f in enumerate(F):
  for i,x in enumerate(f):
   y=f[(i+1)%len(f)];k=tuple(sorted([x,y]));vf[x].append(j)
   if k not in ed:ed[k]=[];ve[x].append(k);ve[y].append(k)
   ed[k].append(j)
 ids={k:n+i for i,k in enumerate(ed)};nf=n+len(ed);W=lil_matrix((nf+len(F),n),dtype=float)
 def fa(row,f,w):
  for i in F[f]:W[row,i]+=w/len(F[f])
 for i,edges in enumerate(ve):
  b=[k for k in edges if len(ed[k])==1]
  if b:
   W[i,i]=.75
   for x,y in b:W[i,x if y==i else y]+=.125
  else:
   d=len(edges);W[i,i]+=(d-3)/d
   for f in vf[i]:fa(i,f,1/(d*len(vf[i])))
   for x,y in edges:W[i,x]+=1/d**2;W[i,y]+=1/d**2
 for k,ff in ed.items():
  row=ids[k];x,y=k;W[row,x]+=1/(2+len(ff) if len(ff)==2 else 2);W[row,y]+=1/(2+len(ff) if len(ff)==2 else 2)
  if len(ff)==2:
   for f in ff:fa(row,f,.25)
 for i in range(len(F)):fa(nf+i,i,1)
 FF=[]
 for j,f in enumerate(F):
  for i,x in enumerate(f):FF.append([x,ids[tuple(sorted([x,f[(i+1)%len(f)]]))],nf+j,ids[tuple(sorted([x,f[(i-1)%len(f)]]))]])
 return W.tocsr(),FF
# Level one retains enough surface detail for fitting, and level two is the
# independent refined geometry for final silhouette verification/export.
W1,F1=ccmap(len(P),F);W2,F2=ccmap(W1.shape[0],F1);Wfine=W2@W1
def edges(f):return np.array(sorted(set(tuple(sorted([x,q[(i+1)%len(q)]])) for q in f for i,x in enumerate(q))),dtype=int)
E1,E2=edges(F1),edges(F2)
# Make local direct vertex degrees of freedom. Interleaved odd angular slots
# follow interpolation of adjacent edited vertices for smoothness at level 0.
roles=['neck-column','neck-root','underchin','mandible','head-blend','head-junction']
free=[]
for name in roles:
 for i in range(0,N//2+1,2):
  for k in ([1,2] if i in [0,N//2] else [0,1,2]):free.append((name,i,k))
G=np.zeros((len(P)*3,len(free)));fi={q:i for i,q in enumerate(free)}
for name in roles:
 ids=seed['semanticRings'][name]
 for i in range(N):
  j=min(i,N-i);sgn=1 if i<=N//2 else -1
  l=j//2*2;r=min(N//2,l+2);t=(j-l)/2
  for k in range(3):
   for n,w in [(l,1-t),(r,t)]:
    f=fi.get((name,n,k))
    if f is not None:G[ids[i]*3+k,f]+=w*(sgn if k==0 else 1)
def deform(q):return P+(G@q).reshape(-1,3)
def project(p,v):
 pp=p.copy();pp[:,1]-=.5;B=pp@R.T
 t=np.clip((p[:,1]+.34)/.36,0,1);t=t*t*(3-2*t);z=(pp+(B-pp)*t[:,None])*scale
 y=np.deg2rad(v['yaw_deg']);dx,dy=v['offset'];return np.c_[z[:,0]*np.cos(y)-z[:,2]*np.sin(y)+dx,z[:,1]+dy]
def source(n):return np.asarray(Image.open(io.BytesIO(sp.check_output(['ffmpeg','-v','error','-i',str(a.video),'-vf',f'select=eq(n\\,{n})','-frames:v','1','-threads','1','-f','image2pipe','-vcodec','png','-']))).convert('RGB')).astype(int)
def observed(v):
 ar=source(v['frame']);rr,gg,bb=ar.transpose(2,0,1);m=(rr-gg>12)&(rr-bb>19)&(rr>150);o=[]
 st=590 if v['frame']==0 else 568 if v['frame'] in [42,30,48,138] else 548
 # Clothing occludes the skin below these rows, so the actual lower basal
 # ring is constrained by continuity, not by a garment silhouette.
 for y in range(st,663,7):
  bb=[]
  for yy in range(y-1,y+2):
   q=ndimage.binary_closing(m[yy],structure=np.ones(9));ix=np.flatnonzero(q);ix=ix[(ix>=105)&(ix<=605)]
   if len(ix)>25:bb.append([ix.min(),ix.max()])
  if not bb:continue
  for i,x in enumerate(np.median(bb,axis=0)):
   o.append([(x-360)/528,(388-y)/528,i])
 return np.array(o)
O=[observed(v) for v in views]
def extent(x,E,ys):
 b=x[E];a,b=b[:,0],b[:,1];dy=b[:,1]-a[:,1]
 t=(ys[None,:]-a[:,1,None])/np.where(abs(dy[:,None])<1e-9,1e-9,dy[:,None])
 ok=(t>=0)&(t<=1)&(abs(dy[:,None])>1e-9)
 X=a[:,0,None]+t*(b[:,0,None]-a[:,0,None])
 return np.c_[np.min(np.where(ok,X,np.inf),axis=0),np.max(np.where(ok,X,-np.inf),axis=0)]
# Filter only edges that could possibly intersect the lower observed rows,
# with margin greater than allowed vertex motion. No camera data enters asset.
cands=[]
for i,v in enumerate(views):
 proj=project(W1@P,v);b=proj[E1][:,:,1];lo=np.min(O[i][:,1])-.095;hi=np.max(O[i][:,1])+.095
 cands.append(E1[(b.max(axis=1)>=lo)&(b.min(axis=1)<=hi)])
def residual(q,indices,level=1):
 pp=(W1 if level==1 else Wfine)@deform(q);vals=[]
 for i in indices:
  o=O[i];e=cands[i] if level==1 else E2;g=extent(project(pp,views[i]),e,o[:,1]);x=g[np.arange(len(o)),o[:,2].astype(int)];vals.append(x-o[:,0])
 return vals
def regularization(q):
 ed=deform(q)-P;rows=np.array([ed[seed['semanticRings'][n]] for n in roles])
 return np.r_[.27*q,.38*(np.roll(rows,1,axis=1)-2*rows+np.roll(rows,-1,axis=1)).ravel(),.36*np.diff(rows,n=2,axis=0).ravel()]
fidx=list(range(5));hidx=list(range(5,8));zero=np.zeros(len(free));bound=np.array([.035 if k==1 else .05 for _,_,k in free])
def fun(q):return np.r_[*residual(q,fidx),regularization(q)]
fit=least_squares(fun,zero,bounds=(-bound,bound),loss='soft_l1',f_scale=.022,max_nfev=a.evals)
out=dict(seed);out['vertices']=deform(fit.x).round(8).tolist();out['schema']='head-neck-v2-direct-sculpt';(a.out/'head-neck-direct.json').write_text(json.dumps(out,separators=(',',':')))
report={'control_count':len(free),'termination':fit.message,'nfev':fit.nfev,'fixed_pose':pose,'metrics':{}}
for l in [1,2]:
 for label,indices in [('fit',fidx),('holdout',hidx)]:
  before=residual(zero,indices,l);after=residual(fit.x,indices,l)
  report['metrics'][f'L{l}_{label}']={'before_mae_H':float(np.mean(abs(np.concatenate(before)))),'after_mae_H':float(np.mean(abs(np.concatenate(after)))),'by_frame':[dict(frame=views[i]['frame'],before=float(np.mean(abs(b))),after=float(np.mean(abs(c))),count=len(b)) for i,b,c in zip(indices,before,after)]}
(a.out/'direct-fit-report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
