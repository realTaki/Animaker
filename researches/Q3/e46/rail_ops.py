"""Common-input only independent rail arclength & local unique normal-plane correspondence."""
import numpy as np,time
B=1001;WIN=.15;ROOT_EPS=1e-10;DEDUP=1e-8

def timed(fn):
 w=time.perf_counter();c=time.process_time();z=fn();return z,dict(wall_s=time.perf_counter()-w,cpu_s=time.process_time()-c)

def arc(v):
 x=np.r_[0,np.cumsum(np.linalg.norm(np.diff(v,axis=0),axis=1))];assert x[-1]>0 and np.min(np.diff(x))>1e-10;return x/x[-1],x[-1]
def interp(p,s):return np.column_stack([np.interp(np.atleast_1d(s),np.linspace(0,1,len(p)),p[:,j])for j in range(3)])
def resample(p):
 t,L=arc(p);return np.column_stack([np.interp(np.linspace(0,1,B),t,p[:,j])for j in range(3)]),L

def plane_root_counts(signed,station):
 # Exact finite segments from the independent 1001 point sample; no source row identity.
 ss=np.linspace(0,1,len(signed));zero=abs(signed)<=ROOT_EPS
 lo,hi=max(0.,station-WIN),min(1.,station+WIN);flat=zero[:-1]&zero[1:];local_flat=bool(np.any(flat&(ss[1:]>=lo)&(ss[:-1]<=hi)))
 a,b=signed[:-1],signed[1:];ii=np.flatnonzero((a*b<0)&~zero[:-1]&~zero[1:]);z=ss[ii]+(ss[ii+1]-ss[ii])*(-a[ii]/(b[ii]-a[ii]));roots=np.sort(np.r_[ss[zero],z]);roots=roots[np.r_[True,np.diff(roots)>DEDUP]] if len(roots) else roots
 local=roots[(roots>=lo-DEDUP)&(roots<=hi+DEDUP)]
 return local,len(roots),local_flat

def known(C,t,rails):
 assert C.shape==(len(t),3) and len(t)>=24 and np.min(np.diff(t))>0 and t[0]==0 and abs(t[-1]-1)<=1e-12 and rails.shape==(2,B,3) and np.isfinite(C).all() and np.isfinite(rails).all()
 T=np.gradient(C,t,axis=0,edge_order=2);n=np.linalg.norm(T,axis=1);assert min(n)>1e-8;T/=n[:,None]
 rows=np.arange(2,len(t)-2,dtype=int);tr=t[rows];center=C[rows];tan=T[rows]
 a=np.stack([interp(p,tr)for p in rails],axis=1);return rows,tr,center,tan,a

def support(C,t,rails):
 rows,tr,center,tan,a=known(C,t,rails);ax=np.einsum('nki,ni->nk',a-center[:,None],tan);width=np.linalg.norm(a[:,0]-a[:,1],axis=1)
 root_s=np.full((len(rows),2),np.nan);local_n=np.zeros((len(rows),2),int);global_n=local_n.copy();flat=np.zeros((len(rows),2),bool)
 for j in range(len(rows)):
  for k,p in enumerate(rails):
   local,gn,lf=plane_root_counts((p-center[j])@tan[j],float(tr[j]));local_n[j,k]=len(local);global_n[j,k]=gn;flat[j,k]=lf
   if len(local)==1 and not lf:root_s[j,k]=local[0]
 valid=np.isfinite(root_s).all(1);s=root_s[valid];mono=bool(len(s) and np.all(np.diff(np.vstack([np.zeros((1,2)),s,np.ones((1,2))]),axis=0)>DEDUP))
 summary={'interior_queries':len(rows),'input_arc_axial_rms_mm':float(np.sqrt(np.mean(ax**2))*1000),'input_arc_chord_width_median_mm':float(np.median(width)*1000),'joint_unique_local_count':int(valid.sum()),'joint_unique_local_fraction':float(valid.mean()),'joint_monotonic_order_supported':mono,'individual_local_no_root':int((local_n==0).sum()),'individual_local_multiple_roots':int((local_n>1).sum()),'individual_local_flat_ambiguous':int(flat.sum()),'individual_global_multiple_roots':int((global_n>1).sum())}
 return summary,rows,root_s,valid

def qualify(C,t,rails):
 z,*_=support(C,t,rails);g={'arc_axial_rms_ge2mm':z['input_arc_axial_rms_mm']>=2,'input_chord_median_ge4mm':z['input_arc_chord_width_median_mm']>=4,'joint_unique_local_ge80pct':z['joint_unique_local_fraction']>=.8,'joint_order_supported':z['joint_monotonic_order_supported']};return {**z,'gates':g,'passed':all(g.values())}
