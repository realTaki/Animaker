import math,collections
import numpy as np
from scipy.spatial import cKDTree
from strict_crossing_gate import exact,cross_exact
def geometry_top(p,f):
 e=np.vstack([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]]);E,iv,ct=np.unique(np.sort(e,axis=1),axis=0,return_inverse=True,return_counts=True);sg=np.bincount(iv,weights=np.where(e[:,0]<e[:,1],1,-1));ar=np.linalg.norm(np.cross(p[f[:,1]]-p[f[:,0]],p[f[:,2]]-p[f[:,0]]),axis=1);vol=float(np.einsum('ij,ij->i',p[f[:,0]],np.cross(p[f[:,1]],p[f[:,2]])).sum()/6)
 return {'V':len(p),'T':len(f),'Euler':len(p)-len(E)+len(f),'boundary':int((ct==1).sum()),'nonmanifold':int((ct>2).sum()),'bad_winding':int(((ct==2)&(sg!=0)).sum()),'degenerate':int((ar<1e-12).sum()),'signed_volume_mm3':vol*1e9}
def strict(p,f,q,g):
 a=p[f];b=q[g];lo,hi=a.min(1),a.max(1);ll,hh=b.min(1),b.max(1);m=((hi>=ll.min(0))&(lo<=hh.max(0))).all(1);n=((hh>=lo.min(0))&(ll<=hi.max(0))).all(1)
 if not m.any()or not n.any():return np.empty((0,2),int)
 return cross_exact(p,f,q,g,selected_a=m,selected_b=n)
def sample(P,F,rng,n=500):
 t=P[F];c=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]);ar=np.linalg.norm(c,axis=1);N=c/np.maximum(ar[:,None],1e-30);ix=rng.choice(len(t),n,p=ar/ar.sum());u=np.sqrt(rng.random(n));w=rng.random(n);b=np.c_[1-u,u*(1-w),u*w];return np.einsum('ni,nij->nj',b,t[ix]),N[ix]
def dist_vec(q,T):
 a,b,c=T.transpose(1,0,2);e=b-a;f=c-a;w=q-a;ee=np.einsum('ij,ij->i',e,e);ff=np.einsum('ij,ij->i',f,f);ef=np.einsum('ij,ij->i',e,f);we=np.einsum('ij,ij->i',w,e);wf=np.einsum('ij,ij->i',w,f);den=ee*ff-ef*ef;ok=den>1e-28;u=np.divide(we*ff-wf*ef,den,out=np.zeros_like(den),where=ok);v=np.divide(wf*ee-we*ef,den,out=np.zeros_like(den),where=ok);inside=ok&(u>=0)&(v>=0)&(1-u-v>=0);r=w-u[:,None]*e-v[:,None]*f;d=np.where(inside,np.einsum('ij,ij->i',r,r),np.inf)
 for x,y in [(a,b),(b,c),(c,a)]:
  h=y-x;w0=q-x;norm=np.einsum('ij,ij->i',h,h);g=np.divide(np.einsum('ij,ij->i',w0,h),norm,out=np.zeros_like(norm),where=norm>1e-28);w0-=np.clip(g,0,1)[:,None]*h;d=np.minimum(d,np.einsum('ij,ij->i',w0,w0))
 return d
def near(q,qn,P,F):
 t=P[F];c=t.mean(1);rad=float(np.linalg.norm(t-c[:,None,:],axis=2).max());tree=cKDTree(c);ij=tree.query(q,k=min(16,len(c)))[1];out=[];ang=[];n=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]);n/=np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1e-30)
 for x,nn,ix in zip(q,qn,ij):
  ix=np.atleast_1d(ix);d=math.sqrt(dist_vec(x,t[ix]).min());ids=np.asarray(tree.query_ball_point(x,d+rad+1e-12));dd=dist_vec(x,t[ids]);j=dd.argmin();out.append(math.sqrt(dd[j]));ang.append(float(np.degrees(np.arccos(np.clip(n[ids[j]]@nn,-1,1)))))
 return np.array(out)*1000,np.array(ang)
def surface(a,b,seed):
 rng=np.random.default_rng(seed);x,n=sample(*a,rng);y,m=sample(*b,rng);u,un=near(x,n,*b);v,vn=near(y,m,*a);return {'source_to_candidate_RMS_mm':float(np.sqrt(np.mean(u*u))),'candidate_to_source_RMS_mm':float(np.sqrt(np.mean(v*v))),'bidirectional_RMS_mm':float(np.sqrt(np.mean(np.r_[u,v]**2))),'source_to_candidate_p95_mm':float(np.quantile(u,.95)),'mean_geometric_normal_angle_deg':float(np.mean(np.r_[un,vn])),'samples_per_direction':500}
def surface600(a,b,seed):
 rng=np.random.default_rng(seed);x,n=sample(*a,rng,n=600);y,m=sample(*b,np.random.default_rng(seed+10000),n=600);u,un=near(x,n,*b);v,vn=near(y,m,*a)
 return {'source_to_candidate_RMS_mm':float(np.sqrt(np.mean(u*u))),'candidate_to_source_RMS_mm':float(np.sqrt(np.mean(v*v))),'bidirectional_RMS_mm':float(np.sqrt(np.mean(np.r_[u,v]**2))),'source_to_candidate_p95_mm':float(np.quantile(u,.95)),'candidate_to_source_p95_mm':float(np.quantile(v,.95)),'bidirectional_p95_mm':float(np.quantile(np.r_[u,v],.95)),'mean_geometric_normal_angle_deg':float(np.mean(np.r_[un,vn])),'samples_per_direction':600}
