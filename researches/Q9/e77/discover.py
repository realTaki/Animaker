"""Standalone unlabelled geometry/trajectory rigid owner candidate estimators. No source model or true labels in input."""
import numpy as np,json,time
from pathlib import Path
D=Path(__file__).resolve().parent;SEED=20261229;NTRIAL=128;THR=.0005;MARGIN=.00025;STAGES=[.010,.005,.002,.001,.0005,.0005]
def rigid(P,Q):
 p=P.mean(0);q=Q.mean(0);U,_,V=np.linalg.svd((P-p).T@(Q-q));R=V.T@np.diag([1,1,np.linalg.det(V.T@U.T)])@U.T;return R,q-R@p
def model(P,Q,i):
 if len(i)<3:return None
 if np.linalg.svd(P[i]-P[i].mean(0),compute_uv=False)[1]<.005:return None
 a=[rigid(P[i],q[i])for q in Q];return np.stack([r for r,t in a]),np.stack([t for r,t in a])
def errors(mod,P,Q):
 R,t=mod;pred=np.einsum('tij,nj->tni',R,P)+t[:,None,:];return np.sqrt(np.mean(np.sum((pred-Q)**2,axis=2),axis=0))
def label(P,Q,mods,threshold=THR):
 e=np.stack([errors(m,P,Q)for m in mods],1);best=e.argmin(1);small=e[np.arange(len(e)),best];large=e[np.arange(len(e)),1-best];keep=(small<=threshold)&((large-small)>=MARGIN);return np.where(keep,best,-1),e
def refine(P,Q,mods):
 history=[];initial,_=label(P,Q,mods)
 stage=([THR]*len(STAGES)) if min(int((initial==k).sum()) for k in (0,1))>=20 else STAGES
 for thr in stage:
   lab,e=label(P,Q,mods,thr);new=[model(P,Q,np.flatnonzero(lab==j))for j in range(2)];history.append({'threshold_mm':thr*1000,'assigned':[int((lab==j).sum())for j in (0,1)],'abstain':int((lab<0).sum())});mods=[m if x is None else x for m,x in zip(mods,new)]
 lab,e=label(P,Q,mods);return mods,lab,history
def kmeans(X,rng):
 j=int(rng.integers(len(X)));dist=((X-X[j])**2).sum(1);k=int(rng.choice(len(X),p=dist/dist.sum()));c=X[[j,k]].copy();prev=None
 for _ in range(40):
   z=((X[:,None,:]-c[None])**2).sum(2).argmin(1)
   if prev is not None and np.array_equal(z,prev):break
   if min(int((z==j).sum())for j in (0,1))<3:return None
   c=np.stack([X[z==j].mean(0)for j in (0,1)]);prev=z.copy()
 return z
def A_init(P,Q):
 rng=np.random.default_rng(SEED);raw=np.concatenate([P,*[x-P for x in Q]],axis=1);scale=np.std(raw,axis=0);X=(raw-raw.mean(0))/np.maximum(scale,1e-6)
 best=None;trials=0;valid=0
 for i in range(NTRIAL):
    z=kmeans(X,rng)
    if z is None:trials+=2;continue
    mods=[model(P,Q,np.flatnonzero(z==k))for k in (0,1)];trials+=2
    if any(m is None for m in mods):continue
    valid+=2;e=np.stack([errors(m,P,Q)for m in mods],1);m=e.min(1);score=(int((m<=THR).sum()),-float(np.mean(np.minimum(m,.005)**2)),-i)
    if best is None or score>best[0]:best=(score,mods,i)
 assert best is not None
 return best[1],{'attempted_group_model_hypotheses':trials,'valid_group_model_hypotheses':valid,'chosen_initial_restart':best[2],'initial_unlabeled_score':list(best[0])}
def B_init(P,Q):
 rng=np.random.default_rng(SEED);remaining=np.arange(len(P));mods=[];trials=0;valid=0;scores=[]
 for k in range(2):
    best=None
    if len(remaining)<3:raise RuntimeError('not enough source unlabeled support for second consensus')
    for i in range(NTRIAL):
      j=rng.choice(remaining,3,replace=False);m=model(P,Q,j);trials+=1
      if m is None:continue
      valid+=1;e=errors(m,P[remaining],Q[:,remaining]);score=(int((e<=THR).sum()),-float(np.mean(np.minimum(e,.005)**2)),-i)
      if best is None or score>best[0]:best=(score,m,e)
    assert best is not None;mods.append(best[1]);scores.append(list(best[0]));remaining=remaining[best[2]>THR]
 return mods,{'attempted_group_model_hypotheses':trials,'valid_group_model_hypotheses':valid,'initial_unlabeled_consensus_scores':scores}
def main():
 z=np.load(D/'private-dev-observations.npz');assert z.files==['P','Q'];P=z['P'];Q=z['Q'];assert P.shape==(256,3)and Q.shape==(3,256,3)
 out={}
 for a,fun in [('A',A_init),('B',B_init)]:
    start=time.monotonic();init,receipt=fun(P,Q);mods,lab,hist=refine(P,Q,init);receipt.update({'final_assignment_count':[int((lab==j).sum())for j in (0,1)],'final_abstain':int((lab<0).sum()),'common_refit_history':hist,'elapsed_s':time.monotonic()-start});out[a]={'models':[{'R':m[0].tolist(),'t':m[1].tolist()}for m in mods],'dev_labels':lab.tolist(),'receipt':receipt}
 (D/'private-discovered-owners.json').write_text(json.dumps({'scope':'unlabelled fixed native material trajectories only; no source true W, raw source IDs, hidden source labels or held material/pose arrays','arms':out},indent=2)+'\n')
 print(json.dumps({a:r['receipt']for a,r in out.items()},indent=2))
if __name__=='__main__':main()
