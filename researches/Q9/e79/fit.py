"""Standalone inverse of sanitized observed native 3D material data, no source model or true W input."""
from pathlib import Path
import json,time,itertools,numpy as np
from scipy.linalg import null_space
D=Path(__file__).resolve().parent
def equal(M,y):
 n=M.shape[1];w=np.ones(n)/n
 if n==1:return w
 N=null_space(np.ones((1,n)));z=np.linalg.lstsq(M@N,y-M@w,rcond=None)[0];return w+N@z
def main():
 t=time.monotonic();z=np.load(D/'private-observed-design.npz');assert z.files==['A','Q'];A,Q=z['A'],z['Q'];assert A.shape==(500,9,4)and Q.shape==(500,9)
 a=[];b=[];direct=[];subsets=[tuple(x)for n in range(1,5)for x in itertools.combinations(range(4),n)];chosen=[]
 for M,y in zip(A,Q):
    w=equal(M,y);direct.append(w);x=np.maximum(w,0);x/=x.sum();a.append(x);best=None
    for k in subsets:
        v=equal(M[:,k],y)
        if np.min(v)<-1e-11:continue
        v=np.maximum(v,0);v/=v.sum();q=np.zeros(4);q[list(k)]=v;e=np.sum((M@q-y)**2);key=(float(e),len(k),k)
        if best is None or key<best[0]:best=(key,q)
    assert best is not None;b.append(best[1]);chosen.append(list(best[0][2]))
 a=np.asarray(a);b=np.asarray(b);direct=np.asarray(direct)
 np.savez_compressed(D/'private-fitted-weights.npz',A=a,B=b,unconstrained=direct)
 out={'actual_rows':len(a),'actual_A_negative_preclip_rows':int((direct<0).any(1).sum()),'actual_A_negative_preclip_min':float(direct.min()),'actual_B_active_support_histogram':{str(k):sum(len(x)==k for x in chosen)for k in range(1,5)},'same_input_objective_RMS_mm':{k:float(np.sqrt(np.mean((np.einsum('nki,ni->nk',A,x)-Q)**2))*1000)for k,x in [('A',a),('B',b)]},'actual_max_B_objective_minus_A_per_row_m2':float(np.max(np.sum((np.einsum('nki,ni->nk',A,b)-Q)**2,axis=1)-np.sum((np.einsum('nki,ni->nk',A,a)-Q)**2,axis=1))),'elapsed_s':time.monotonic()-t}
 (D/'fit-receipt.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
if __name__=='__main__':main()
