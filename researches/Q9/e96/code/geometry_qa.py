from model import *
from base.qa.strict_crossing_gate import exact
def stat(d):
 x=np.linalg.norm(d,axis=1)*1000;return {'V':len(x),'RMSMM':float(np.sqrt(np.mean(x*x)))if len(x)else None,'p95MM':float(np.percentile(x,95))if len(x)else None,'maxMM':float(x.max())if len(x)else None}
def physical(p,F,sel):
 t=p[F];v=np.linalg.norm(np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]),axis=1)
 return {'strict':set(map(tuple,exact(p,F,sel).tolist())),'degenerate':set(map(int,np.flatnonzero((v<=1e-14)&sel)))}
def rel(a,b):return {k:{'source':len(v),'candidate':len(b[k]),'new':len(b[k]-v),'removed':len(v-b[k]),'newNativeIDs':sorted(b[k]-v)}for k,v in a.items()}
def angles(p,F,e):
 t=p[F];nn=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]);z=np.linalg.norm(nn,axis=1);n=np.divide(nn,z[:,None],out=np.zeros_like(nn),where=z[:,None]>1e-14);a,b=e.T;ok=(z[a]>1e-14)&(z[b]>1e-14)
 h=np.full(len(e),np.nan);h[ok]=np.degrees(np.arccos(np.clip(np.einsum('ij,ij->i',n[a[ok]],n[b[ok]]),-1,1)));return h
def boundary(p,F,e,z):
 a=angles(p,F,e);ok=np.isfinite(a)&np.isfinite(z);q=abs(a[ok]-z[ok]);return {'actualValidBoundaryEdges':int(ok.sum()),'actualNewUndefinedEdges':int((np.isfinite(z)&~np.isfinite(a)).sum()),'actualP95ChangeDeg':float(np.percentile(q,95))if len(q)else None,'actualMaxChangeDeg':float(q.max())if len(q)else None}
def seam_gap(p,groups):
 gg=[]
 for x in groups:
  q=p[x];gg.append(float(np.linalg.norm(q[:,None,:]-q[None,:,:],axis=2).max()*1000))
 return {'actualExactCoincidentGroups':len(gg),'actualMaxGapMM':max(gg,default=0.)}
def selmask(h,sel):return (h>=0)&sel[np.maximum(h,0)]
def held(a,b,sel):
 v=selmask(a[0],sel);w=selmask(b[0],sel);i=v&w;u=v|w
 return {'actualSourceLocalWinnerPixels':int(v.sum()),'actualCandidateLocalWinnerPixels':int(w.sum()),'actualLocalMaskIoU':float(i.sum()/u.sum())if u.any()else None,'actualLocalCommonDepthMM':float(np.mean(abs(a[1][i]-b[1][i]))*1000)if i.any()else None}
