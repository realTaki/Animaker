from pathlib import Path
import json,hashlib
import numpy as np
from scipy.ndimage import gaussian_filter1d
D=Path(__file__).resolve().parent;q=json.load(open(D/'qualification.json'));r=np.load(D/'private-observed-paths.npz');p=r['paths'];N=p.shape[1];jmap=r['dtw_index'];m=np.load(D/'private-observation.npz');S=q['source_cam']['S'];px=q['source_cam']['span_m']/S;ctr=np.array(q['source_cam']['center_m'])
P={};W={};results={};axes=[(np.array([-1,0,0.]),np.array([0,1,0.])),(np.array([0,0,-1.]),np.array([0,1,0.]))]
def unit(a):return a/np.maximum(np.linalg.norm(a,axis=-1,keepdims=True),1e-30)
def widths(pts,mask):
 t=unit(np.gradient(pts,axis=0));n=np.stack([-t[:,1],t[:,0]],axis=1);W=[]
 for v,a in zip(pts,n):
  out=[]
  for sign in [-1,1]:
   steps=np.arange(0,180,.25);x=v+steps[:,None]*a*sign;ix=np.floor(x[:,0]).astype(int);iy=np.floor(x[:,1]).astype(int);ok=(ix>=0)&(ix<S)&(iy>=0)&(iy<S);inside=np.zeros(len(steps),bool);inside[ok]=mask[iy[ok],ix[ok]];off=np.where(~inside)[0]
   # medial source skeleton can wander a fraction outside at terminal; record not qualified rather than extrapolate.
   out.append(float(steps[off[0]])if len(off) else 0.)
  W.append(out)
 return np.array(W),n
rawW=[widths(p[i],m[f'iso_{[180,90][i]}'])for i in range(2)]
for k in 'AB':
 g=p[1].copy()if k=='A'else np.stack([np.interp(jmap,np.arange(N),p[1,:,i])for i in range(2)],1)
 w1=rawW[1][0]if k=='A'else np.stack([np.interp(jmap,np.arange(N),rawW[1][0][:,i])for i in range(2)],1)
 n1=rawW[1][1]if k=='A'else np.stack([np.interp(jmap,np.arange(N),rawW[1][1][:,i])for i in range(2)],1)
 c=np.c_[ctr[0]-(p[0,:,0]-S/2)*px,ctr[1]-(.5*(p[0,:,1]+g[:,1])-S/2)*px,ctr[2]-(g[:,0]-S/2)*px]
 C=gaussian_filter1d(c,1.2,axis=0,mode='nearest');C[[0,-1]]=c[[0,-1]];T=unit(np.gradient(C,axis=0));lift=[];norms=[];angles=[]
 for i,(a,b)in enumerate(axes):
  v=np.c_[T@a,-(T@b)];nn=np.linalg.norm(v,axis=1);n=unit(np.c_[-v[:,1],v[:,0]]);lift.append(n[:,0,None]*a-n[:,1,None]*b);norms.append(nn);on=rawW[0][1]if i==0 else n1;angles.append(np.degrees(np.arccos(np.clip(abs((n*unit(on)).sum(1)),0,1))))
 sine=np.sqrt(np.clip(1-(lift[0]*lift[1]).sum(1)**2,0,1));good=(sine>=.20)&(norms[0]>.15)&(norms[1]>.15);runs=[];st=None
 for i,z in enumerate(good):
  if not z and st is None:st=i
  if z and st is not None:runs.append([st,i-1]);st=None
 if st is not None:runs.append([st,N-1])
 angleok=(angles[0]<=20)&(angles[1]<=20);positive=(rawW[0][0].min(1)>.0)&(w1.min(1)>.0);fraction=float(good.mean());long=max([b-a+1 for a,b in runs],default=0)
 results[k]={'rank_qualified_samples':int(good.sum()),'total':N,'rank_fraction':fraction,'unqualified_contiguous_runs':runs,'max_unqualified_run':long,'min_rank_sine':float(sine.min()),'normal_compatibility_both_fraction':float(angleok.mean()),'positive_actual_source_width_both':int(positive.sum()),'median_normal_disagreement_degrees':[float(np.median(x))for x in angles],'full_two_view_section_admission':bool(fraction>=.9 and long<=6 and angleok.mean()>=.85)}
 P[k]=C;W[k]=np.stack([rawW[0][0],w1])
# exact branch-aware source DTW normalized near-optimal corridor; fixed transitions as prior.
d0=gaussian_filter1d(np.gradient(p[:,:,1],axis=1),1.5,axis=1);sg=np.where(abs(d0)>.25,np.sign(d0),0);cost=((p[0,:,None,1]-p[1,None,:,1])/4.)**2+.25*((sg[0,:,None]*sg[1,None,:])<0);band=int(.2*(N-1));moves=[(1,1),(1,2),(2,1)]
def trans(i,j,a,b):
 x=cost[i,j]
 if (a,b)!=(1,1):x+=.5*(cost[i-1,j-1]+cost[i-a//2,j-b//2])
 return x
f=np.full((N,N),np.inf);f[0,0]=cost[0,0]
for i in range(N):
 for j in range(max(0,i-band),min(N,i+band+1)):
  if i==0 and j==0:continue
  for a,b in moves:
   if i>=a and j>=b:f[i,j]=min(f[i,j],f[i-a,j-b]+trans(i,j,a,b))
rev=np.full((N,N),np.inf);rev[-1,-1]=0
for i in range(N-1,-1,-1):
 for j in range(min(N-1,i+band),max(-1,i-band-1),-1):
  if i==N-1 and j==N-1:continue
  for a,b in moves:
   x=i+a;y=j+b
   if x<N and y<N:rev[i,j]=min(rev[i,j],trans(x,y,a,b)+rev[x,y])
co=(f+rev)<=f[-1,-1]+1.;sp=[]
for i in range(N):
 j=np.flatnonzero(co[i]);sp.append(int(j[-1]-j[0])if len(j)else None)
res={'two_view_support':results,'DTW_ambiguity_corridor':{'near_opt_threshold_normalized_total_cost':1,'actual_best_cost':float(f[-1,-1]),'source_indices_with_cells':sum(v is not None for v in sp),'median_partner_spread_samples':float(np.median([v for v in sp if v is not None])),'max_partner_spread_samples':max(v for v in sp if v is not None),'within_five_samples_fraction':float(np.mean([v<=5 for v in sp if v is not None]))},'scope':'No source true target 3D interior input, no held. Two projection directions only constrain transverse support, not unique twist/camber.'}
np.savez_compressed(D/'private-conditional-centrelines.npz',A=P['A'],B=P['B'],source_width_A=W['A'],source_width_B=W['B'])
(D/'support-result.json').write_text(json.dumps(res,indent=2));print(res)
