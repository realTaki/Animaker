"""One actual native anchor+context-only XPBD-style lower shell midsurface prototype."""
from pathlib import Path
import numpy as np,time,json,collections,hashlib
from scipy.spatial import cKDTree
from constants import *
def unit(x):
 n=np.linalg.norm(x,axis=-1,keepdims=True)
 if not np.isfinite(n).all()or np.any(n<1e-10):raise RuntimeError('singular frame/direction')
 return x/n
def frame_grid(P):
 q=P.reshape(-1,W,3);u=np.empty_like(q);v=np.empty_like(q);u[:,1:-1]=q[:,2:]-q[:,:-2];u[:,0]=q[:,1]-q[:,0];u[:,-1]=q[:,-1]-q[:,-2];v[1:-1]=q[2:]-q[:-2];v[0]=q[1]-q[0];v[-1]=q[-1]-q[-2];u=unit(u);n=unit(np.cross(u,v));v=np.cross(n,u);return np.stack((u,v,n),axis=-1).reshape(-1,3,3)
def frame_tri(T):
 u=unit(T[:,1]-T[:,0]);n=unit(np.cross(u,T[:,2]-T[:,0]));v=np.cross(n,u);return np.stack((u,v,n),axis=-1)
def color(edges):
 groups=[];used=[]
 for k,(i,j) in enumerate(edges):
  for r,seen in enumerate(used):
   if i not in seen and j not in seen:groups[r].append(k);seen.update((i,j));break
  else:groups.append([k]);used.append({i,j})
 return [np.array(x,int)for x in groups]
def edges_from(F):
 E=collections.defaultdict(list)
 for k,f in enumerate(F):
  for i,j in zip(f,np.roll(f,-1)):
   E[tuple(sorted((int(i),int(j))))].append(next(int(x)for x in f if x not in (i,j)))
 edge=np.array(sorted(E));bend=np.array(sorted({tuple(sorted(q))for q in E.values()if len(q)==2 and q[0]!=q[1] and tuple(sorted(q))not in E}));return edge,bend
def solve_dist(X,A,l,groups,w,lam,c):
 alpha=c/(DT*DT)
 for ids in groups:
  i,j=A[ids].T;d=X[i]-X[j];L=np.linalg.norm(d,axis=1);n=d/np.maximum(L[:,None],1e-15);dl=(-(L-l[ids])-alpha*lam[ids])/(w[i]+w[j]+alpha);lam[ids]+=dl
  X[i]+=w[i,None]*dl[:,None]*n;X[j]-=w[j,None]*dl[:,None]*n
def closest(x,T):
 A=T[:,0];U=T[:,1]-A;V=T[:,2]-A;d=x-A;uu=np.sum(U*U,1);uv=np.sum(U*V,1);vv=np.sum(V*V,1);du=np.sum(d*U,1);dv=np.sum(d*V,1);det=uu*vv-uv*uv;ok=det>1e-25;l=np.divide(du*vv-dv*uv,det,out=np.zeros_like(det),where=ok);m=np.divide(dv*uu-du*uv,det,out=np.zeros_like(det),where=ok);b=np.stack((1-l-m,l,m),1);inside=ok&(b>=0).all(1);B=[];dst=[]
 q=np.einsum('vi,vij->vj',b,T);B.append(b);dst.append(np.where(inside,np.sum((q-x)**2,1),np.inf))
 for i,j in ((0,1),(1,2),(2,0)):
  q=T[:,i];e=T[:,j]-q;t=np.clip(np.sum((x-q)*e,1)/np.maximum(np.sum(e*e,1),1e-30),0,1);bb=np.zeros((len(T),3));bb[:,i]=1-t;bb[:,j]=t;B.append(bb);dst.append(np.sum((q+t[:,None]*e-x)**2,1))
 di=np.stack(dst,1);k=np.argmin(di,1);bb=np.stack(B,1)[np.arange(len(T)),k];cp=np.einsum('vi,vij->vj',bb,T);return np.sqrt(di[np.arange(len(T)),k]),bb,cp
def segment_hits(O,X,T):
 e1=T[:,1]-T[:,0];e2=T[:,2]-T[:,0];r=X-O;h=np.cross(r,e2);det=np.sum(e1*h,1);scale=np.linalg.norm(e1,axis=1)*np.linalg.norm(e2,axis=1)*np.linalg.norm(r,axis=1);ok=(scale>0)&(abs(det)>1e-9*scale);inv=np.divide(1.,det,out=np.zeros_like(det),where=ok);s=O-T[:,0];u=inv*np.sum(s*h,1);q=np.cross(s,e1);v=inv*np.sum(r*q,1);t=inv*np.sum(e2*q,1)
 return ok&(u>1e-5)&(v>1e-5)&(u+v<1-1e-5)&(t>1e-5)&(t<1-1e-5)
def contact_candidates(X,old,T,margin,w,adj=None,F=None):
 if not len(T):return (np.empty(0,int),)*2+(np.empty((0,3)),np.empty((0,3)),np.empty(0),0)
 c=T.mean(1);r=np.linalg.norm(T-c[:,None],axis=2).max(1);tree=cKDTree(c);q=(X+old)*.5;rr=r.max()+np.linalg.norm(X-old,axis=1)*.5+margin
 ls=tree.query_ball_point(q,rr);ln=np.array([len(z)for z in ls]);i=np.repeat(np.arange(len(X)),ln);j=np.concatenate([np.asarray(z,int)for z in ls])if len(i)else np.zeros(0,int)
 if len(i)==0:return i,j,np.empty((0,3)),np.empty((0,3)),np.empty(0),0
 pp=T[j];lo=pp.min(1);hi=pp.max(1);a=np.minimum(X[i],old[i])-margin;b=np.maximum(X[i],old[i])+margin;ok=((hi>=a)&(lo<=b)).all(1)&(w[i]>0)
 if adj is not None:ok&=~adj[i[:,None],F[j]].any(1)
 i=i[ok];j=j[ok]
 if len(i)==0:return i,j,np.empty((0,3)),np.empty((0,3)),np.empty(0),0
 pp=T[j];dist,bar,cp=closest(X[i],pp);nn=np.cross(pp[:,1]-pp[:,0],pp[:,2]-pp[:,0]);L=np.linalg.norm(nn,axis=1);nn/=np.maximum(L[:,None],1e-15);side=np.where(np.sum((old[i]-pp[:,0])*nn,1)>=0,1.,-1.);n=nn*side[:,None];dep=np.sum((X[i]-cp)*n,1);hit=segment_hits(old[i],X[i],pp);corr=margin-dep;valid=(L>1e-12)&((dist<margin)|hit)&(corr>0);i=i[valid];j=j[valid];bar=bar[valid];n=n[valid];corr=corr[valid]
 if not len(i):return i,j,bar,n,corr,0
 attempted=len(i);order=np.lexsort((j,-corr,i));i=i[order];j=j[order];bar=bar[order];n=n[order];corr=corr[order];first=np.r_[True,i[1:]!=i[:-1]]
 return i[first],j[first],bar[first],n[first],corr[first],attempted
def body_project(X,old,T,w):
 i,j,bar,n,c,attempt=contact_candidates(X,old,T,.0014,w);z=np.minimum(c,.005);X[i]+=n*z[:,None]
 return attempt,len(i),int((c>.005).sum())
def self_project(X,old,F,w,adj):
 i,j,b,n,c,attempt=contact_candidates(X,old,X[F],.0022,w,adj,F)
 if len(i):
  f=F[j];den=w[i]+np.sum(w[f]*b*b,axis=1);z=np.minimum(c,.005)/np.maximum(den,1e-15);delta=np.zeros_like(X);np.add.at(delta,i,w[i,None]*z[:,None]*n)
  for k in range(3):np.add.at(delta,f[:,k],-w[f[:,k],None]*b[:,k,None]*z[:,None]*n)
  X+=delta
 return attempt,len(i),int((c>.005).sum())
def kabsch_initial(x,a,b):
 A=a-a.mean(0);B=b-b.mean(0);u,s,vh=np.linalg.svd(A.T@B);R=u@vh
 if np.linalg.det(R)<0:u[:,-1]*=-1;R=u@vh
 return (x-a.mean(0))@R+b.mean(0)
def main():
 clock=time.monotonic();init=np.load(ROOT/'private-initial.npz');drv=np.load(ROOT/'private-driver.npz');ctx=np.load(ROOT/'private-context.npy',mmap_mode='r');P=init['mid'][:LOW].copy();F=init['midF'];anchors=drv['anchors'];HF=drv['ctxF'];w=np.ones(LOW);w[14*W:15*W]=.65;w[15*W:16*W]=.35;w[16*W:]=0;A,B=edges_from(F);ag,bg=color(A),color(B);ar=np.linalg.norm(P[A[:,0]]-P[A[:,1]],axis=1);br=np.linalg.norm(P[B[:,0]]-P[B[:,1]],axis=1)
 adj=np.eye(LOW,dtype=bool);adj[A[:,0],A[:,1]]=True;adj[A[:,1],A[:,0]]=True
 X=P.copy();pred=kabsch_initial(P,anchors[0,2*W:],anchors[1,2*W:]);v=(pred-P)*30.;v*=np.minimum(1,2/np.maximum(np.linalg.norm(v,axis=1),1e-15))[:,None]
 lower=np.minimum(P.min(0),anchors.min((0,1)))-.8;upper=np.maximum(P.max(0),anchors.max((0,1)))+.8;out=[X.copy()];stats=[];g=np.array([0,-9.81,0])
 for step in range(1,2*(len(FRAMES)-1)+1):
  if time.monotonic()-clock>720:raise SystemExit('STOP solver wall cap 720s')
  k=(step-1)//2;frac=.5 if step%2 else 1.;anc=anchors[k]*(1-frac)+anchors[k+1]*frac;C=ctx[k].astype(float)*(1-frac)+ctx[k+1].astype(float)*frac
  old=X.copy();v=.985*v+DT*g;X+=v*DT;X[-W:]=anc[-W:]
  la=np.zeros(len(A));lb=np.zeros(len(B));BC=np.zeros(3,int);SC=np.zeros(3,int)
  # Actual native collider context; choose exact triangle AABB broadphase around actual predicted midpoint region.
  Ct=C[HF];pmin=np.minimum(old.min(0),X.min(0))-.015;pmax=np.maximum(old.max(0),X.max(0))+.015;keep=((Ct.max(1)>=pmin)&(Ct.min(1)<=pmax)).all(1);T=Ct[keep];del Ct
  for it in range(ITER):
   solve_dist(X,A,ar,ag,w,la,2e-7);solve_dist(X,B,br,bg,w,lb,1e-4)
   X[14*W:15*W]+=.18*(anc[:W]-X[14*W:15*W]);X[15*W:16*W]+=.35*(anc[W:2*W]-X[15*W:16*W]);X[-W:]=anc[-W:]
   if it in (1,3,5):
    BC+=body_project(X,old,T,w);SC+=self_project(X,old,F,w,adj);X[-W:]=anc[-W:]
  if np.any(X<lower)or np.any(X>upper)or not np.isfinite(X).all():raise SystemExit('STOP numeric/envelope bound, no candidate')
  v=(X-old)/DT
  stats.append({'step':step,'actual_context_triangles':len(T),'body_attempted':int(BC[0]),'body_active':int(BC[1]),'body_cap':int(BC[2]),'self_attempted':int(SC[0]),'self_active':int(SC[1]),'self_cap':int(SC[2])})
  if step%2==0:out.append(X.copy())
  if step%20==0:print('cloth substep',step,'sec',time.monotonic()-clock,'collisions',BC.tolist(),SC.tolist(),'context',len(T),flush=True)
 out=np.array(out);assert len(out)==len(FRAMES);np.savez_compressed(ROOT/'private-sim-mid.npz',mid=out,edge=A,bend=B,initial_edge_lengths=ar)
 # Reconstruct original shell and source-owned trim P using only independent mid trajectory, actual initial relative offsets and known fixed upper source.
 start_mid=init['mid'];f0=frame_grid(start_mid);start_shell=init[PANEL+'_P'];raw=init['raw_shell'];lower_raw=init['lower_raw'];offset=start_shell-start_mid[raw%N];allfront=np.load(ROOT/'private-frontF.npy')
 # Exact original front topology from authored grid (matches source generator).
 tf0=frame_tri(start_mid[allfront]);result={n:[]for n in OWNED}
 for k,X in enumerate(out):
  # Full upper mid values are not fit inputs; reconstruct from actual known fixed shell upper rows.
  q=start_mid.copy();q[:LOW]=X
  rawup=drv[PANEL+'_upper'][k];upp_idx=np.flatnonzero(~lower_raw);b=np.full((2*N,3),np.nan);valid=upp_idx<2*N;b[upp_idx[valid]]=rawup[valid];q[16*W:]=(b[16*W:N]+b[N+16*W:2*N])*.5;assert np.isfinite(q).all()
  f=frame_grid(q);rot=f@f0.transpose(0,2,1);z=np.empty_like(start_shell);z[~lower_raw]=rawup;ids=raw[lower_raw]%N;z[lower_raw]=q[ids]+np.einsum('vij,vj->vi',rot[ids],offset[lower_raw]);result[PANEL].append(z)
  tf=frame_tri(q[allfront]);rt=tf@tf0.transpose(0,2,1)
  for n in TRIMS:
   face=init[n+'_face'];bar=init[n+'_bary'];affected=init[n+'_affected'];ori=init[n+'_P'];ids=face[affected];r0=np.einsum('vi,vij->vj',bar[affected],start_mid[allfront[ids]]);r1=np.einsum('vi,vij->vj',bar[affected],q[allfront[ids]]);a=np.empty_like(ori);a[~affected]=drv[n+'_upper'][k];a[affected]=r1+np.einsum('vij,vj->vi',rt[ids],ori[affected]-r0);result[n].append(a)
 for n in OWNED:assert np.max(np.linalg.norm(result[n][0]-init[n+'_P'],axis=1))<1e-9,n
 np.savez_compressed(ROOT/'private-sim-raw.npz',**{n:np.asarray(v)for n,v in result.items()})
 receipt={'actual_steps':len(stats),'actual_frames':len(out),'structural_edges':len(A),'bend_proxy_pairs':len(B),'source_anchor_only':True,'source_free_future_target_excluded':True,'elapsed_s':time.monotonic()-clock,'contact_sums':{n:sum(r[n]for r in stats)for n in ('body_attempted','body_active','body_cap','self_attempted','self_active','self_cap')},'actual_initial_raw_P_match_mm':{n:float(np.max(np.linalg.norm(result[n][0]-init[n+'_P'],axis=1))*1000)for n in OWNED},'all_steps':stats}
 (ROOT/'solver-receipt.json').write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps({k:v for k,v in receipt.items()if k!='all_steps'},indent=2),flush=True)
if __name__=='__main__':main()
