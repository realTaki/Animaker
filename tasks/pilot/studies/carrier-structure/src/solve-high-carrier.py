import numpy as np, scipy.sparse as sp,json,hashlib,time
from scipy.optimize import lsq_linear
from pathlib import Path
q=np.load('study/high-carrier-input.npz');p=q['proposalMM'];E=q['E'];length=q['edgeLenMM'];bp=q['boundP'];bn=q['boundN'];n=len(p)
free=np.flatnonzero((bp+bn)>1e-11);ok=np.zeros(n,bool);ok[free]=True
ed=E[ok[E].any(1)];l=length[ok[E].any(1)];m=len(ed)
# Penalize first derivative of chart displacement near a fixed physical support or
# directional-clearance limit. This does not optimize old geometric normals.
D=sp.coo_matrix((np.r_[1/l,-1/l],(np.r_[np.arange(m),np.arange(m)],np.r_[ed[:,0],ed[:,1]])),shape=(m,n)).tocsr()[:,free]
A=sp.vstack([sp.eye(len(free)),2.5*D],format='csr')
target=np.r_[p[free],np.zeros(m)]
t=time.time();sol=lsq_linear(A,target,bounds=(-bn[free],bp[free]),tol=1e-8,lsmr_tol=1e-9,max_iter=100)
d=np.zeros(n);d[free]=sol.x
assert np.all(d<=bp+1e-9)and np.all(d>=-bn-1e-9)
assert not np.any(d[q['hard']])
print('solution',sol.status,'free',len(free),'max',float(abs(d).max()),number:=int(sum(abs(d)>2)), 'seconds',time.time()-t,flush=True)
P=q['P'];I=q['I'];new=P.copy();new[:,2]+=d/1000
edge=np.unique(np.sort(np.concatenate((I[:,[0,1]],I[:,[1,2]],I[:,[2,0]]),axis=0),axis=1),return_inverse=True,axis=None) if False else None
# Real physical adjacent-face turn in broad affected patch; report after solution, no tune.
from collections import defaultdict
ef=defaultdict(list)
for fi,f in enumerate(I):
 for a,b in zip(f,np.roll(f,-1)):ef[tuple(sorted((a,b)))].append(fi)
affected=np.any(abs(d[I])>1e-6,axis=1);roi=np.array([v for v in ef.values()if len(v)==2 and affected[v].any()])
def normal(p):
 t=p[I];a=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]);return a/np.linalg.norm(a,axis=1)[:,None]
def stats(P):
 n=normal(P);a=np.degrees(np.arccos(np.clip(np.sum(n[roi[:,0]]*n[roi[:,1]],1),-1,1)));return dict(p95=float(np.quantile(a,.95)),mean=float(np.mean(a)),over25=int(sum(a>25)),max=float(max(a)))
result=dict(scope='analytic sagittal+lateral carrier prior, exact protected actual high ring/landmark/morph/physical attachments, 9mm graph C2 collar, one bounded smooth chart projection, actual triangle-ray direction quotas',preregSHA=hashlib.sha256(Path('study/high-carrier-protocol.md').read_bytes()).hexdigest(),sourceGuardSHA=hashlib.sha256(Path('study/high-carrier-guard.json').read_bytes()).hexdigest(),actualHighMoved=int(sum(abs(d)>1e-8)),actualHighOver2mm=number,maxLocalMM=float(abs(d).max()),physicalEdges=len(roi),oldNormalTurn=stats(P),newNormalTurn=stats(new),iterations=int(sol.nit),solverStatus=int(sol.status),runtimeSec=time.time()-t,deltaZMetres=[[int(i),float(v/1000)]for i,v in enumerate(d) if abs(v)>1e-9])
Path('study/high-carrier-control.json').write_text(json.dumps(result,indent=2))
np.savez('study/high-carrier-solved.npz',deltaMM=d,roiFacePairs=roi)
print(result['oldNormalTurn'],result['newNormalTurn'],flush=True)
