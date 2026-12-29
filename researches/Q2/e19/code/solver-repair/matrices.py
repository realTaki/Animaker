"""Read-only recover locked original matrix and verify it recreates original actual objective."""
from pathlib import Path
import hashlib,json
import numpy as np
D=Path(__file__).parent;W=D.parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def ah(a):
 a=np.asarray(a);h=hashlib.sha256();h.update(a.dtype.str.encode()+str(a.shape).encode()+a.tobytes());return h.hexdigest()
def original():
 old=json.loads((W/'candidate-freeze.json').read_text());assert sha(W/'candidate-freeze.json')=='4c242d7a8a4a6982cdaa6fcb0466e0b58ea4943d90202a5ed33919fcc3e8c5c8'
 assert sha(W/'fit-receipt.json')==old['fitReceiptSHA']=='ed4fb23a0945e7eb0d61c9c8f7a1d8dbcfd0d0316c01fb626f501047c7211dfd'
 ns={'__file__':str(W/'fit.py'),'__name__':'__main__'};source=(W/'fit.py').read_text().split(' setup=time.monotonic()-st;out=')[0];exec(compile(source,str(W/'fit.py'),'exec'),ns)
 M,y,groups,A,B,P,I,active=[ns[k]for k in ('M','y','groups','A','B','P','I','active')]
 q=json.loads((W/'fit-receipt.json').read_text());errs={}
 for name,H in [('A',A),('B',B)]:
  oldcoef=np.asarray(q['arms'][name]['coefficientMm']);delta=H@oldcoef;rr=M@delta-y
  terms={k:float(np.sum(rr[groups==k]**2))for k in ('normal','profile','L2','edge')}
  errs[name]=max(abs(v-q['arms'][name]['physicalResidualTerms'][k])for k,v in terms.items())
  assert errs[name]<1e-12
  if name=='B':
   a=np.load(W/'private-candidates/B.npz');new=P.copy();new[active,2]+=delta/1000;assert np.array_equal(new,a['P'])and np.array_equal(a['I'],I)
 zero={k:float(np.sum(y[groups==k]**2))for k in ('normal','profile','L2','edge')}
 assert max(abs(zero[k]-q['seedResidual'][k])for k in zero)<1e-12
 rec={'arrayHashes':{k:ah(ns[k])for k in ('M','y','groups','A','B','P','I','active')},'matrixShape':list(M.shape),'physicalRows':q['physicalObjectiveRows'],'maxOriginalObjectiveTermError':errs,'oldBPhysicalCandidateExactlyReproducedFromOriginalCoefficients':True,'originalFitSourceSHA':sha(W/'fit.py'),'originalPrefitSHA':old['prefitSHA'],'originalFitReceiptSHA':old['fitReceiptSHA'],'scope':'exact matrix reconstructed from frozen original inputs and pre-solver code; original TRF did not serialize matrix bytes; matching its recorded residuals and exact B actual P verifies reconstruction'}
 return ns,rec
if __name__=='__main__':
 ns,rec=original();(D/'reconstructed-matrix-lock.json').write_text(json.dumps(rec,indent=2)+'\n');print(rec)
