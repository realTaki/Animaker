from pathlib import Path
import os
import sys,json,hashlib,time
import numpy as np
from PIL import Image
from scipy.ndimage import binary_erosion,distance_transform_edt
from scipy.stats import qmc
sys.path.insert(0,str(Path(os.environ['ANIMAKE_REPO']).resolve(strict=True)/'base/qa'))
from render_views import Camera,raster
W=Path(__file__).parent;base=np.load(W/'base-natural-C.npz');P,I=base['P'],base['I'];host=np.load(W/'host.npz');H,HT=host['P'],host['I'];assert len(P)==194 and len(I)==384
w=np.ones(len(P));w[:32]=0;w[32:48]=.4;w[48:64]=.8;w[193]=0.;center=(P.min(0)+P.max(0))/2;half=np.ptp(P,axis=0)/2
basis=np.zeros((4,len(P),3));basis[0,:,0]=w;basis[1,:,1]=w*np.maximum((P[:,1]-center[1])/half[1],0);basis[2,:,1]=-w*np.maximum((center[1]-P[:,1])/half[1],0);basis[3,:,2]=w*(P[:,2]-center[2])/half[2]
def warp(q):return P+np.einsum('k,kij->ij',q,basis)*.001
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
C=[Camera([0,1.2774296466019754,.02181328162975492],.2201117921597632,y,0,(180,180))for y in [0,45,90]]
hostDepth=[raster(c(H),HT,c.size,one_sided=False)[2]for c in C]
def render(U,i):
 c=C[i];hit,_,dep=raster(c(U),I,c.size,one_sided=False);m=(dep>hostDepth[i])&np.isfinite(dep)
 return m,np.isfinite(hostDepth[i])|np.isfinite(dep)
obs=[(np.array(Image.open(W/f'train/y{y:03d}-180-ear.png'))>0,np.array(Image.open(W/f'train/y{y:03d}-180-full.png'))>0)for y in [0,45,90]]
def boundary(a,b):
 A=a&~binary_erosion(a);B=b&~binary_erosion(b)
 return float(distance_transform_edt(~A)[B].mean()+distance_transform_edt(~B)[A].mean()) if A.any()and B.any() else 360.
def extent(m):
 yy,xx=np.nonzero(m);return [int(yy.min()),int(yy.max())]if len(yy)else None
def single(m,y):
 z=np.flatnonzero(m[y]);return [int(z.min()),int(z.max())]if len(z)and np.all(np.diff(z)==1)else None
rows=[]
for k,(a,b) in enumerate(obs):
 base=render(P,k)[0];ab=extent(a);bb=extent(base);r=np.unique(np.round(np.linspace(ab[0]+.10*(ab[1]-ab[0]),ab[1]-.10*(ab[1]-ab[0]),11)).astype(int))
 rows.append([int(y)for y in r if single(a,y) is not None and single(base,y)is not None])
 assert len(rows[-1])>=3,'No reliable observed common rows'
def signed(m,k):
 a,b=obs[k];ab=extent(a);bb=extent(m);ev=[]
 for y in rows[k]:
  r=single(a,y);d=single(m,y);ev.append({'rowPx180':y,'source':r,'candidate':d,'signedEdgePx360':None if d is None else [2*(d[0]-r[0]),2*(d[1]-r[1])]})
 topbtm=None if bb is None else [2*(bb[0]-ab[0]),2*(bb[1]-ab[1])]
 err=np.mean([20. if q['signedEdgePx360']is None else np.mean(abs(np.array(q['signedEdgePx360']))) for q in ev])
 score=float(err+.5*(sum(abs(x)for x in topbtm)if topbtm is not None else 40)+.5*boundary(a,m))
 return score,{'rows':ev,'signedTopBottomPx360':topbtm,'earBoundaryPx360':boundary(a,m),'earIoU':float((a&m).sum()/max((a|m).sum(),1))}
def main():
 start=time.monotonic();grid=qmc.scale(qmc.Sobol(4,scramble=False).random_base2(6),[-2.5,-2,-2,-3],[3.5,4,4,4]);grid=np.vstack([np.zeros(4),grid]);allrec=[];proposals=[];best=[None,None]
 for i,q in enumerate(grid):
  U=warp(q);proposals.append(U);ar=[];br=[];detail=[]
  for k in range(3):
   m,h=render(U,k);orig,full=obs[k];iou=float((full&h).sum()/max((full|h).sum(),1));A=(1-iou)+.02*boundary(full,h);B,rr=signed(m,k)
   ar.append(A);br.append(B);detail.append({'global':{'iou':iou,'boundaryPx360':boundary(full,h)},'local':rr})
  a,b=float(np.mean(ar)),float(np.mean(br));allrec.append({'id':i,'q':q.tolist(),'globalScore':a,'localScore':b,'detail':detail})
  for k,v in enumerate([a,b]):
   if best[k] is None or v<best[k][0]:best[k]=(v,i)
 # Frozen proposal bank is actual edits derived from natural existing C, not error injection.
 np.savez(W/'proposal-bank.npz',P=np.array(proposals),I=I,params=grid)
 for name,r in zip(['A','B'],best):np.savez(W/f'candidate-{name}.npz',P=proposals[r[1]],I=I,q=grid[r[1]])
 rec={'elapsedFitSec':time.monotonic()-start,'selected':{name:{'id':r[1],'score':r[0],'q':grid[r[1]].tolist(),'sha':sha(W/f'candidate-{name}.npz')}for name,r in zip(['A','B'],best)},'actualProposalBankSHA':sha(W/'proposal-bank.npz'),'trainReliableRows':rows,'details':allrec,'initialId':0}
 (W/'fit-receipt.json').write_text(json.dumps(rec,indent=2)+'\n');(W/'candidate-freeze.json').write_text(json.dumps({'preregSHA':sha(W/'preregister.md'),'prefitSHA':sha(W/'prefit.sha256'),'fitReceiptSHA':sha(W/'fit-receipt.json'),'bankSHA':rec['actualProposalBankSHA'],'selected':rec['selected']},indent=2)+'\n')
 print(rec['selected'],flush=True)
if __name__=='__main__':main()
