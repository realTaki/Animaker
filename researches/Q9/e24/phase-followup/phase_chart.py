"""Source-only correction of a material chart from known hem and native quads, no shape estimation."""
from pathlib import Path
import numpy as np,json
from scipy.sparse import coo_matrix,diags
from scipy.sparse.linalg import spsolve
D=Path(__file__).resolve().parent;BASE=Path('${ANIMAKE_ORIGINAL_SKIRT_STUDY}')
a=np.load(BASE/'private-chart-fit-input.npz');b=np.load(BASE/'private-native-source.npz');r=np.load(D/'private-rails.npz');X=a['chart'];F=b['Skirt_F'];maps=r['ring'];u0=r['u0'];P=len(X)
ed=np.unique(np.sort(F[:,[0,1,1,2,2,0]].reshape(-1,2),axis=1),axis=0)
delta=np.full(P,np.nan)
delta[maps]=((u0[None]-X[maps,0]+.5)%1-.5)
delta[np.unique(a['topI'])]=0
fixed=np.flatnonzero(np.isfinite(delta));free=np.flatnonzero(~np.isfinite(delta))
d=X[ed[:,0]]-X[ed[:,1]];d[:,0]=(d[:,0]+.5)%1-.5
w=1/np.maximum(np.linalg.norm(d,axis=1),1e-8);S=coo_matrix((np.r_[w,w],(np.r_[ed[:,0],ed[:,1]],np.r_[ed[:,1],ed[:,0]])),shape=(P,P)).tocsr();L=diags(np.array(S.sum(1)).ravel())-S
delta[free]=spsolve(L[free][:,free].tocsc(),-L[free][:,fixed]@delta[fixed]);Y=X.copy();Y[:,0]=(X[:,0]+delta)%1
Y[a['topI'],0]=X[a['topI'],0];Y[a['hemI'],0]=X[a['hemI'],0]
def area(q):
 t=q[F].copy();d=t[:,1:]-t[:,:1];d[:,:,0]=(d[:,:,0]+.5)%1-.5
 return d[:,0,0]*d[:,1,1]-d[:,1,0]*d[:,0,1]
A=area(X);B=area(Y);ratio=B/A
samephase=(Y[maps,0]-u0[None]+.5)%1-.5
rep={'lower_locked_rail_V':len(np.unique(maps)),'top_fixed_V':len(np.unique(a['topI'])),'upper_harmonic_free_V':len(free),'phase_error_max_cycle':float(abs(samephase).max()),'A_signs':{'positive':int((A>0).sum()),'negative':int((A<0).sum())},'B_signs':{'positive':int((B>0).sum()),'negative':int((B<0).sum())},'new_opposite_chart_facets':int((ratio<=0).sum()),'min_chart_area_ratio':float(ratio.min()),'area_ratio_p05':float(np.percentile(ratio,5)),'max_correction_cycle':float(np.max(np.abs(delta))),'prior_chart_area_sign_consistent':bool((A<0).all()or(A>0).all())}
(D/'phase-chart-qualification.json').write_text(json.dumps(rep,indent=2)+'\n');np.savez_compressed(D/'private-phase-chart.npz',chart_A=X,chart_B=Y,delta=delta)
print(json.dumps(rep,indent=2))
