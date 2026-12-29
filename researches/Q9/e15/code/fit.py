from pathlib import Path
import os
import sys,json,time,hashlib
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve,lsqr
from scipy.ndimage import binary_erosion,distance_transform_edt
from PIL import Image
sys.path.insert(0,str(Path(os.environ['ANIMAKE_REPO']).resolve(strict=True)/'base/qa'))
from render_views import Camera,raster
D=Path(__file__).parent;S=360;SPAN=.048;CTR=np.array([.0684,1.149,.026]);M=96
interface=np.load(D/'interface.npz');XYZ=interface['boundaryXYZ'];B=interface['boundaryUV'];boundaryX=(XYZ[:,0]-CTR[0])*1000
src=np.load(D/'train-side-normal-observation.npz');N=src['normalCamera'].astype(float);valid=src['visible']&(N[:,:,2]>.2)&np.isfinite(N).all(2)
GX=np.zeros(valid.shape);GY=np.zeros(valid.shape);GX[valid]=-N[:,:,0][valid]/N[:,:,2][valid];GY[valid]=N[:,:,1][valid]/N[:,:,2][valid]
charts={n:np.load(D/f'{n}-chart.npz')for n in ['low','dense']};obs=[np.array(Image.open(D/f'train-y{y}-mask.png'))>0 for y in [60,90,120]];cams=[Camera(CTR,SPAN,y,0,(S,S))for y in [60,90,120]]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def chart(n):
 q=charts[n];uv,I=q['UV'],q['I'];assert np.array_equal(uv[:M],B)
 return uv,I
def harmonic(uv,I):
 count=len(uv);adj=[set()for _ in range(count)]
 for f in I:
  for a,b in zip(f,np.roll(f,-1)):adj[a].add(b);adj[b].add(a)
 R=[];C=[];V=[];rhs=np.zeros(count-M)
 for i in range(M,count):
  k=i-M;R.append(k);C.append(k);V.append(len(adj[i]))
  for j in adj[i]:
   if j<M:rhs[k]+=boundaryX[j]
   else:R.append(k);C.append(j-M);V.append(-1)
 A=coo_matrix((V,(R,C)),shape=(count-M,count-M)).tocsr();x=spsolve(A,rhs)
 return np.r_[boundaryX,x]
def hit_chart(uv,I):
 h,b,d=raster(np.c_[uv,np.zeros(len(uv))],I,(S,S),one_sided=False);return h,b
def solve(uv,I):
 dt=time.monotonic();ha=harmonic(uv,I);h,b=hit_chart(uv,I);ok=valid&(h>=0);nc=np.bincount(h[ok],minlength=len(I));sx=np.bincount(h[ok],weights=GX[ok],minlength=len(I));sy=np.bincount(h[ok],weights=GY[ok],minlength=len(I))
 # gradients of scalar depth (mm) with respect to chart coordinates (mm).
 Q=(uv-180)*SPAN/360*1000;A0=np.concatenate([Q[I],np.ones((len(I),3,1))],axis=2);G=np.linalg.inv(A0)[:,:2,:]
 R=[];C=[];V=[];rhs=[];n=len(uv)-M
 for i,f in enumerate(I):
  if not nc[i]:continue
  wt=np.sqrt(nc[i]);t=np.array([sx[i],sy[i]])/nc[i]
  for a in range(2):
   rr=len(rhs);q=t[a]
   for v,g in zip(f,G[i,a]):
    if v<M:q-=g*boundaryX[v]
    else:R.append(rr);C.append(v-M);V.append(g*wt)
   rhs.append(q*wt)
 normalRows=len(rhs)
 for j in range(n):R.append(len(rhs));C.append(j);V.append(.15);rhs.append(.15*ha[M+j])
 Z=coo_matrix((V,(R,C)),shape=(len(rhs),n)).tocsr();rhs=np.array(rhs);fit=lsqr(Z,rhs,atol=1e-11,btol=1e-11,iter_lim=4000)
 X=np.r_[boundaryX,fit[0]];assert np.isfinite(X).all()
 return X,ha,{'seconds':time.monotonic()-dt,'validNormalPixels':int(ok.sum()),'trianglesWithNormalSupport':int((nc>0).sum()),'normalRows':normalRows,'unknowns':n,'lsqrStop':fit[1],'iterations':fit[2],'residualRms':float(np.sqrt(np.mean((Z@fit[0]-rhs)**2)))}
def project_dense(denseX,denseUV,denseI,lowUV,lowI,lowH):
 st=time.monotonic();dh,db=hit_chart(denseUV,denseI);lh,lb=hit_chart(lowUV,lowI);ok=valid&(lh>=0)&(dh>=0)
 High=(denseX[denseI[dh[ok]]]*db[ok]).sum(1);L=lowI[lh[ok]];co=lb[ok];m=len(High);n=len(lowUV)-M
 rhs=High-(co*np.where(L<M,boundaryX[np.minimum(L,M-1)],0)).sum(1)
 R=np.broadcast_to(np.arange(m)[:,None],L.shape)[L>=M];C=L[L>=M]-M;V=co[L>=M]
 # Dense positional retopo fit; independent high terrain samples, exact native interface.
 row=np.r_[R,np.arange(m,m+n)];col=np.r_[C,np.arange(n)];val=np.r_[V,np.full(n,.15)];rhs=np.r_[rhs,.15*lowH[M:]]
 Z=coo_matrix((val,(row,col)),shape=(m+n,n)).tocsr();fit=lsqr(Z,rhs,atol=1e-11,btol=1e-11,iter_lim=4000);x=np.r_[boundaryX,fit[0]]
 return x,{'seconds':time.monotonic()-st,'positionalDenseSamples':m,'unknowns':n,'iterations':fit[2],'lsqrStop':fit[1],'actualDenseProjectionRmsMm':float(np.sqrt(np.mean((Z@fit[0]-rhs)[:m]**2)))}
def world(uv,x):
 p=np.c_[CTR[0]+x/1000,CTR[1]-(uv[:,1]-180)*SPAN/S,CTR[2]-(uv[:,0]-180)*SPAN/S];p[:M]=XYZ
 return p
def metric(a,b):
 ea=a&~binary_erosion(a);eb=b&~binary_erosion(b)
 d=float((distance_transform_edt(~ea)[eb].mean()+distance_transform_edt(~eb)[ea].mean())*.5)if ea.any()and eb.any()else 360.
 return float((a&b).sum()/max((a|b).sum(),1)),d
def choose(X,ha,uv,I):
 st=time.monotonic();results=[];poses=[]
 for k in [.85,1.,1.15]:
  U=world(uv,ha+k*(X-ha));rows=[]
  for c,m in zip(cams,obs):
   h,_,_=raster(c(U),I,c.size,one_sided=False);rows.append(metric(m,h>=0))
  score=float(np.mean([1-iou+.02*d for iou,d in rows]));results.append({'amplitude':k,'score':score,'trainIoUBoundary':rows});poses.append(U)
 j=int(np.argmin([x['score']for x in results]));return poses[j],{'seconds':time.monotonic()-st,'selected':j,'proposals':results}
if __name__=='__main__':
 st=time.monotonic();u,i=chart('low');v,j=chart('dense')
 A,ah,ra=solve(u,i);B,bh,rb=solve(v,j);r,rr=project_dense(B,v,j,u,i,ah)
 U,sa=choose(A,ah,u,i);V,sb=choose(r,ah,u,i)
 # UV CCW in right/down coordinates maps to outward -X; reverse order for physical +X.
 lowI=i[:,[0,2,1]];highI=j[:,[0,2,1]]
 np.savez(D/'candidate-A.npz',P=U,I=lowI);np.savez(D/'candidate-B.npz',P=V,I=lowI);np.savez(D/'candidate-B-dense-intermediate.npz',P=world(v,B),I=highI)
 rec={'totalSeconds':time.monotonic()-st,'directLowNormalSolve':ra,'independentHighNormalSolve':rb,'highToLowPositionRetopo':rr,'AAmplitudeSelection':sa,'BAmplitudeSelection':sb,'sourceBoundaryPExact':bool(np.array_equal(U[:M],XYZ)and np.array_equal(V[:M],XYZ)),'sameLowFinalIExact':True,'freshHighIndependent':True,'candidateSha':{k:sha(D/k)for k in ['candidate-A.npz','candidate-B.npz','candidate-B-dense-intermediate.npz']}}
 (D/'fit-receipt.json').write_text(json.dumps(rec,indent=2)+'\n');(D/'candidate-freeze.json').write_text(json.dumps({'preregSHA':sha(D/'preregister.md'),'prefitSHA':sha(D/'prefit.sha256'),'fitReceiptSHA':sha(D/'fit-receipt.json'),'candidateSha':rec['candidateSha']},indent=2)+'\n');print(rec,flush=True)
