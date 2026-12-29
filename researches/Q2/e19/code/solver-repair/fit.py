"""Authorized solver-only replacement on exact recovered original physical matrices."""
from pathlib import Path
import json,time
import numpy as np
from scipy.optimize import lsq_linear
from matrices import original,sha
D=Path(__file__).parent;W=D.parent
ns,actual=original();locked=json.loads((D/'reconstructed-matrix-lock.json').read_text());assert actual==locked
M,y,groups,A,B,P,I,active,taper,verts,wts=[ns[k]for k in ('M','y','groups','A','B','P','I','active','taper','verts','wts')]
st=time.monotonic();out=D/'private-candidates';out.mkdir(mode=0o700,exist_ok=True);old=json.loads((W/'fit-receipt.json').read_text())
def obj(a):
 d=M@a-y
 return {k:float(np.sum(d[groups==k]**2))for k in ('normal','profile','L2','edge')}
r={}
for name,B0 in [('A',A),('B',B)]:
 t0=time.monotonic();H=M@B0;f=lsq_linear(H,y,bounds=(-8.,8.),method='bvls',tol=1e-10,lsq_solver='exact',max_iter=152)
 delta=B0@f.x;P1=P.copy();P1[active,2]+=delta/1000
 assert np.array_equal(P1[~active],P[~active])and np.array_equal(P1[:,:2],P[:,:2])and np.isfinite(P1).all()and np.max(abs(delta))<=8+1e-8
 vals=obj(delta);rec={'controls':H.shape[1],'actualMatrixRank':int(np.linalg.matrix_rank(H)),'success':bool(f.success),'status':int(f.status),'optimality':float(f.optimality),'iterations':int(f.nit),'elapsedSolveSeconds':time.monotonic()-t0,'coefficientsMm':f.x.tolist(),'physicalResidualTerms':vals,'objective':sum(vals.values()),'originalTRFObjective':old['arms'][name]['objective'],'originalTRFSuccess':old['arms'][name]['success'],'maxPhysicalDeltaMm':float(abs(delta).max()),'actualChangedVertices':int(np.count_nonzero(delta)),'boundsCount':int(np.sum(np.abs(f.x)>=8-1e-8)),'exactOutsideAndXY':True}
 if name=='B':
  ob=np.load(W/'private-candidates/B.npz');rec['maxPositionDifferenceFromOriginalSuccessfulTRFBMm']=float(np.max(np.linalg.norm(P1-ob['P'],axis=1))*1000)
  rec['semanticFunctions']=old['arms']['B']['semanticFunctions'];rec['positiveNormalizedOverlapMaxRowSum']=old['arms']['B']['positiveNormalizedOverlapMaxRowSum']
 if f.success:
  np.savez(out/f'{name}.npz',P=P1,I=I,active=active,deltaMm=delta,coeff=f.x);rec['physicalCandidateSHA']=sha(out/f'{name}.npz')
 r[name]=rec;print(name,{k:v for k,v in rec.items()if k not in ('coefficientsMm','semanticFunctions')},flush=True)
report={'solver':'scipy lsq_linear BVLS exact, tol1e-10, max_iter152 both arms','originalMatrixLockSHA':sha(D/'reconstructed-matrix-lock.json'),'originalMatrixHashesExact':actual['arrayHashes'],'seedResidual':old['seedResidual'],'physicalRows':old['physicalObjectiveRows'],'arms':r,'elapsedFitSeconds':time.monotonic()-st}
(D/'fit-receipt.json').write_text(json.dumps(report,indent=2)+'\n')
(D/'candidate-freeze.json').write_text(json.dumps({'numericalRepairPrefitSHA':sha(D/'prefit.sha256'),'originalFitFreezeSHA':sha(W/'candidate-freeze.json'),'fitReceiptSHA':sha(D/'fit-receipt.json'),'matrixLockSHA':sha(D/'reconstructed-matrix-lock.json'),'bothFitSuccess':all(r[k]['success']for k in ('A','B')),'candidates':{k:sha(out/f'{k}.npz')for k in r if r[k]['success']},'nativeTargetTruthNotRead':True},indent=2)+'\n')
