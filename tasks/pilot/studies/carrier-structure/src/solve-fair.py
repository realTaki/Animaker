import numpy as np, scipy.sparse as sp, json, hashlib, time
from scipy.optimize import lsq_linear
from collections import defaultdict
from pathlib import Path
t=time.time(); q=np.load('study/fair-input.npz'); P=q['P'].astype(float)*1000; low=q['low']*1000; I=q['I']; S=sp.load_npz('study/cc1-linear.npz'); free=np.where(q['free'])[0]; D=S[:,free].toarray()
a,b,c=P[I[:,0]],P[I[:,1]],P[I[:,2]]; u=b-a; v=c-a
nv=np.cross(u,v); ar=np.linalg.norm(nv,axis=1); N=nv/ar[:,None]
# derivative cross(u,v) / dZa,b,c, direct coefficients in mm.
ez=np.array([0,0,1.])
db=np.cross(ez,v);dc=np.cross(u,ez);da=-db-dc
dn=[]
for dd in (da,db,dc): dn.append((dd-N*np.sum(dd*N,axis=1)[:,None])/ar[:,None])
E=defaultdict(list)
for k,row in enumerate(I):
 for a,b in zip(row,np.roll(row,-1)):E[tuple(sorted((a,b)))].append(k)
assert all(len(v)==2 for v in E.values())
edges=np.array(list(E)); incid=np.array(list(E.values()))
moving=np.any(q['highSupport'][I],axis=1)
ok=(moving[incid].any(1))&(N[incid,2]>.25).all(1)&(P[edges,1].mean(1)>1477)&(P[edges,1].mean(1)<1615)
inc=incid[ok];ed=edges[ok]
normder=np.stack(dn,axis=1); dx=normder[inc[:,0]];dy=normder[inc[:,1]]
# d normal / d low control: (edge,3 corners,3 xyz) * (edge,3 corners,low free)
M=np.einsum('eik,eij->ekj',dx,D[I[inc[:,0]]])-np.einsum('eik,eij->ekj',dy,D[I[inc[:,1]]])
target=N[inc[:,1]]-N[inc[:,0]]
w=np.sqrt(np.linalg.norm(P[ed[:,0]]-P[ed[:,1]],axis=1)/3)
A=np.vstack(((M*w[:,None,None]).reshape(-1,len(free)),.045*np.eye(len(free))))
B=np.r_[(target*w[:,None]).ravel(),np.zeros(len(free))]
fit=lsq_linear(A,B,bounds=(-3,3),tol=1e-9,lsmr_tol='auto',max_iter=100)
disp=np.zeros(len(low));disp[free]=fit.x/1000
Q=P.copy();Q[:,2]+=S@disp*1000
def normal(P):
 v=P[I]; n=np.cross(v[:,1]-v[:,0],v[:,2]-v[:,0]);return n/np.linalg.norm(n,axis=1)[:,None]
nq=normal(Q)
angles=lambda normals: np.degrees(np.arccos(np.clip(np.sum(normals[inc[:,0]]*normals[inc[:,1]],axis=1),-1,1)))
a0=angles(N); a1=angles(nq)
s=lambda k:dict(mean=float(np.mean(k)),p50=float(np.median(k)),p95=float(np.quantile(k,.95)),max=float(np.max(k)),over25=int(np.sum(k>25)))
print('free',len(free),'active',np.sum(abs(fit.x)>1e-7),'bound',np.sum(abs(fit.x)>2.999),'displacement mm',np.max(abs(fit.x)),np.max(abs(S@disp))*1000)
print('true pair angles',s(a0),s(a1))
np.savez('study/fair-candidate.npz',low=low/1000,deltaZ=disp,roiEdges=ed,roiFacePairs=inc)
Path('study/fair-control.json').write_text(json.dumps(dict(control_count=len(free),method='bounded CC1 high normal jump linearization',deltaZMetres=[[int(i),float(disp[i])] for i in free.tolist()],edges=len(inc),boundsMM=3,regularizer=.045,fitStatus=int(fit.status),iterations=fit.nit,old=s(a0),new=s(a1),highMaxDeltaMm=float(max(abs(S@disp))*1000),runtimeS=time.time()-t,preregSHA=hashlib.sha256(Path('study/fair-protocol.md').read_bytes()).hexdigest()),indent=2))
