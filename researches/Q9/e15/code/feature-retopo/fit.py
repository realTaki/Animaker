"""One high-only low retopology depth solve; no native source truth."""
from pathlib import Path
import os
import numpy as np,json,time,hashlib,ast,sys
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve,lsqr
D=Path(__file__).parent;W=D.parent;S=360;SPAN=.048;CTR=np.array([.0684,1.149,.026]);M=96
sys.path.insert(0,str(Path(os.environ['ANIMAKE_REPO']).resolve(strict=True)/'base/qa'))
from render_views import raster
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def edges(F):
 E={}
 for i,f in enumerate(F):
  for a,b in zip(f,np.roll(f,-1)):E.setdefault(tuple(sorted((int(a),int(b)))),[]).append(i)
 return E
z=np.load(W/'interface.npz');XYZ=z['boundaryXYZ'];boundaryX=(XYZ[:,0]-CTR[0])*1000
s=ast.parse((W/'fit.py').read_text());need={'harmonic','hit_chart','world'}
exec(compile(ast.Module(body=[x for x in s.body if isinstance(x,ast.FunctionDef) and x.name in need],type_ignores=[]),'fithelpers','exec'))
def G(U,F):
 q=(U-180)*SPAN/S*1000
 a=np.concatenate([q[F],np.ones((len(F),3,1))],axis=2)
 return np.linalg.inv(a)[:,:2,:]
if __name__=='__main__':
 st=time.monotonic();p=np.load(W/'candidate-B-dense-intermediate.npz');q=np.load(W/'dense-chart.npz');c=np.load(D/'chart-C.npz');U,F=q['UV'],q['I'];u,f=c['UV'],c['I']
 assert np.array_equal(p['I'],F[:,[0,2,1]]) and np.array_equal(u[:M],U[:M])and np.array_equal(p['P'][:M],XYZ)
 X=(p['P'][:,0]-CTR[0])*1000
 h,b=hit_chart(U,F);k,l=hit_chart(u,f);ok=(h>=0)&(k>=0)
 high=(X[F[h[ok]]]*b[ok]).sum(1);lo=f[k[ok]];coeff=l[ok];m=len(high);n=len(u)-M
 rhs=high-(coeff*np.where(lo<M,boundaryX[np.minimum(lo,M-1)],0)).sum(1)
 R=np.broadcast_to(np.arange(m)[:,None],lo.shape)[lo>=M].tolist();C=(lo[lo>=M]-M).tolist();V=coeff[lo>=M].tolist();rhs=rhs.tolist()
 ha=harmonic(u,f)
 for i in range(n):R.append(len(rhs));C.append(i);V.append(.15);rhs.append(.15*ha[M+i])
 # Seam gradient uses high carrier actual physical coordinates only, no source truth or outside normal.
 g0=G(U,F);g1=G(u,f);ed0=edges(F);ed1=edges(f)
 for a in range(M):
  e=tuple(sorted((a,(a+1)%M)));assert len(ed0[e])==len(ed1[e])==1
  i,j=ed0[e][0],ed1[e][0];target=g0[i]@X[F[i]]
  for g,beta in zip(g1[j],target):
   t=len(rhs)
   for k,v in zip(f[j],g):
    if k<M:beta-=v*boundaryX[k]
    else:R.append(t);C.append(k-M);V.append(v*4)
   rhs.append(beta*4)
 Z=coo_matrix((V,(R,C)),shape=(len(rhs),n)).tocsr();rhs=np.array(rhs);fit=lsqr(Z,rhs,atol=1e-11,btol=1e-11,iter_lim=4000)
 Y=np.r_[boundaryX,fit[0]];P=world(u,Y);I=f[:,[0,2,1]];T=P[I];A=np.cross(T[:,1]-T[:,0],T[:,2]-T[:,0]);qual=np.linalg.norm(A,axis=1)/np.sum((T-np.roll(T,-1,axis=1))**2,axis=(1,2))
 err=Z@fit[0]-rhs
 rec={'seconds':time.monotonic()-st,'positionalDenseSamples':m,'unknowns':n,'harmonicWeight':.15,'gradientWeight':4.,'seamRows':len(rhs)-m-n,'amplitude':1.,'lsqrStop':int(fit[1]),'iterations':int(fit[2]),'actualDenseProjectionRmsMm':float(np.sqrt(np.mean(err[:m]**2))),'seamGradientResidualRmsUnweighted':float(np.sqrt(np.mean((err[m+n:]/4)**2))),'minPhysicalTriangleQuality':float(qual.min()),'minTriangleAreaM2':float(np.linalg.norm(A,axis=1).min()*.5),'minOutwardNormalX':float(np.min(A[:,0]/np.linalg.norm(A,axis=1))),'boundaryExact':bool(np.array_equal(P[:M],XYZ)),'V':len(P),'T':len(I),'finite':bool(np.isfinite(P).all())}
 rec['fitGate']=bool(rec['finite'] and rec['boundaryExact'] and len(P)==148 and len(I)==198 and min(qual)>=.035 and np.min(A[:,0])>0)
 (D/'fit-receipt.json').write_text(json.dumps(rec,indent=2)+'\n');print(rec,flush=True)
 if not rec['fitGate']:raise SystemExit('physical patch pre-gate failed; no candidate accepted')
 np.savez(D/'candidate-C.npz',P=P,I=I)
 (D/'candidate-freeze.json').write_text(json.dumps({'preregSHA':sha(D/'preregister.md'),'prechartSHA':sha(D/'prechart.sha256'),'prefitSHA':sha(D/'prefit.sha256'),'chartReceiptSHA':sha(D/'chart-receipt.json'),'fitReceiptSHA':sha(D/'fit-receipt.json'),'candidateSha':{'candidate-C.npz':sha(D/'candidate-C.npz')},'oldFreezeSha':sha(W/'candidate-freeze.json')},indent=2)+'\n')
