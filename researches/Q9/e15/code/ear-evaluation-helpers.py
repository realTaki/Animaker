"""Exact generic function definitions selected by the frozen Sick ear evaluator; no source model data."""

def closest(queries,P,T):
 tri=P[T];a,b,c=tri[:,0],tri[:,1],tri[:,2]
 v=b-a;w=c-a;vv=(v*v).sum(1);ww=(w*w).sum(1);vw=(v*w).sum(1);den=vv*ww-vw*vw
 results=[]
 for m in range(0,len(queries),128):
  X=queries[m:m+128];d=X[:,None]-a[None];dv=(d*v).sum(2);dw=(d*w).sum(2)
  u=np.divide(dv*ww-dw*vw,den,out=np.zeros_like(dv),where=den>1e-22);t=np.divide(dw*vv-dv*vw,den,out=np.zeros_like(dw),where=den>1e-22)
  bary=np.stack([1-u-t,u,t],axis=2);p=np.einsum('qti,tij->qtj',bary,tri);ds=((p-X[:,None])**2).sum(2)
  ds[(bary.min(2)<0)|(den[None]<=1e-22)]=np.inf
  for j,k in [(0,1),(1,2),(2,0)]:
   z=tri[:,k]-tri[:,j];D=X[:,None]-tri[None,:,j];l=(z*z).sum(1)
   w1=np.clip(np.divide((D*z).sum(2),l,out=np.zeros(D.shape[:2]),where=l>1e-22),0,1);pt=tri[None,:,j]+w1[:,:,None]*z
   dist=((pt-X[:,None])**2).sum(2);choose=dist<ds
   bw=np.zeros_like(bary);bw[:,:,j]=1-w1;bw[:,:,k]=w1
   bary[choose]=bw[choose];ds[choose]=dist[choose]
  t=ds.argmin(1);row=np.arange(len(X));results.extend(zip(t,bary[row,t],np.sqrt(ds[row,t])))
 i,b,d=zip(*results);return np.array(i),np.array(b),np.array(d)

def areas(P,T):return np.linalg.norm(np.cross(P[T[:,1]]-P[T[:,0]],P[T[:,2]]-P[T[:,0]]),axis=1)/2

def sample(P,T,N=8192):
 pts=qmc.Sobol(3,scramble=False).random_base2(int(np.log2(N)));a=areas(P,T);k=np.searchsorted(np.cumsum(a)/a.sum(),pts[:,0],side='right')
 u=np.sqrt(pts[:,1]);b=np.c_[1-u,u*(1-pts[:,2]),u*pts[:,2]]
 return np.einsum('ni,nij->nj',b,P[T[k]])

def stats(d):
 d=np.asarray(d)*1000
 return {'meanMm':float(d.mean()),'medianMm':float(np.median(d)),'p95Mm':float(np.quantile(d,.95)),'maxMm':float(d.max())}

def geometry(P,T):
 d=Counter(tuple(sorted((int(a),int(b))))for t in T for a,b in zip(t,np.roll(t,-1)))
 direction=Counter((int(a),int(b))for t in T for a,b in zip(t,np.roll(t,-1)))
 ar=areas(P,T)
 return {'V':len(P),'T':len(T),'Euler':len(np.unique(T))-len(d)+len(T),'boundary':sum(x==1 for x in d.values()),'nonmanifold':sum(x>2 for x in d.values()),'sameDirected':sum(x>1 for x in direction.values()),'degenerate':int((ar<1e-12).sum()),'signedVolumeM3':float((P[T[:,0]]*np.cross(P[T[:,1]],P[T[:,2]])).sum()/6),'selfStrict':len(exact(P.astype(float),T,np.ones(len(T),bool)))}

def area_norm(P,T):
 N=np.zeros_like(P);n=np.cross(P[T[:,1]]-P[T[:,0]],P[T[:,2]]-P[T[:,0]])
 for k in range(3):np.add.at(N,T[:,k],n)
 return N/np.maximum(np.linalg.norm(N,axis=1,keepdims=True),1e-30)
