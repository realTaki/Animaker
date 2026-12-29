"""Standalone sanitized input ONLY graph fits. No original source path/import/held file."""
from pathlib import Path
import argparse,hashlib,json,time
import numpy as np
from scipy.sparse import csr_matrix,diags
from scipy.sparse.linalg import spsolve
p=argparse.ArgumentParser();p.add_argument('--input',required=True);p.add_argument('--expected-sha',required=True);p.add_argument('--output',required=True);a=p.parse_args();f=Path(a.input);O=Path(a.output);H=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();assert H(f)==a.expected_sha
z=np.load(f);assert set(z.files)=={'localF','localE','localVertexCount','rimLocal','rimRawBindP','anchorLocal','anchorObservedRawBindP','rimLengths'}
N=int(z['localVertexCount']);F=z['localF'];E=z['localE'];rim=z['rimLocal'];obs=z['anchorLocal'];known=np.r_[rim,obs];P=np.vstack([z['rimRawBindP'],z['anchorObservedRawBindP']]);free=np.setdiff1d(np.arange(N),known)
assert N==826 and F.shape==(1570,3)and len(rim)==84 and len(obs)==96 and len(free)==646 and len(np.unique(known))==180 and np.isfinite(P).all()
A=csr_matrix((np.ones(len(E)*2),(np.r_[E[:,0],E[:,1]],np.r_[E[:,1],E[:,0]])),shape=(N,N));L=diags(np.asarray(A.sum(1)).ravel())-A;O.mkdir(exist_ok=False);out={}
for arm,M in [('A',L),('B',L.T@L)]:
 t=time.perf_counter();M=M.tocsr();q=np.zeros((N,3));q[known]=P;b=-M[free][:,known]@P;q[free]=spsolve(M[free][:,free],b);assert np.array_equal(q[known],P)and np.isfinite(q).all()
 residual=M[free]@q;file=O/f'{arm}-geometry.npz';np.savez_compressed(file,P=q,localF=F);out[arm]={'geometrySHA256':H(file),'actualFreeEquationMaxAbsResidual':float(abs(residual).max()),'actualObjectiveEnergy':float(np.sum(q*(M@q))),'actualSolveWallSeconds':time.perf_counter()-t,'hardConstraintCount':len(known),'unprovidedVertexCount':len(free)}
with (O/'fit-receipt.json').open('x')as h:json.dump({'sanitizedInputSHA256':H(f),'arms':out},h,indent=2);h.write('\n')
print(out,flush=True)
