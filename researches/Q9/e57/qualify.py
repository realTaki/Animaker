"""Source-only eligible adjacency and same K feasibility from sanitized native triangles. Never reads private truth."""
from pathlib import Path
from collections import Counter
import json,hashlib,time
import numpy as np
from scipy.optimize import milp,Bounds,LinearConstraint
from scipy.sparse import coo_matrix,vstack,csr_matrix
from edges import eligible
D=Path(__file__).parent;S=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def constraints(n,y,K):
 e=len(y);one=coo_matrix((np.ones(e*2),(y.ravel(),np.repeat(np.arange(e),2))),shape=(n,e)).tocsr();c=vstack([one,csr_matrix(np.ones((1,e)))],format='csr')
 return LinearConstraint(c,np.r_[np.zeros(n),K],np.r_[np.ones(n),K])
if __name__=='__main__':
 for l in (D/'source-prequalification-lock.sha256').read_text().splitlines():
    h,p=l.split(maxsplit=1);assert S(D/p)==h
 c=json.load(open(D/'qualify-config.json'));r={}
 for z in c['domains']:
    k=z['id'];p=D/'observed'/f'{k}.npz';s=np.load(p);assert set(s.files)=={'P','T','UV','N','M'};t=time.monotonic();edges,stats,deg=eligible(s,c['minimumTriangleNormalArea2M2'],c['sourceUVEdgeCoordinateContinuityTolerance'],c['sourceUVUsefulArea2NormalizedThreshold'])
    Y=np.asarray([x[:2]for x in edges],int);n=len(s['T']);K=int(n*c['fixedMatchedPairFractionOfTriangleCount']);C=len(edges);cnt=Counter(Y.ravel().tolist());uv=sum(x[4]for x in edges)
    # Feasibility only from the sanitized adjacency. Objective is identically zero, no geometry/UV scores, no candidate pairs kept.
    f=milp(np.zeros(C),integrality=np.ones(C),bounds=Bounds(np.zeros(C),np.ones(C)),constraints=constraints(n,Y,K),options={'time_limit':c['sourceOnlyFeasibilityMilpTimeLimitSeconds']})
    ok=False
    if f.x is not None:
       picked=f.x>.5;v=Y[picked];ok=bool(len(v)==K and len(np.unique(v))==2*K and np.max(np.abs(f.x-np.round(f.x)))<1e-6)
    r[k]={'actualObservedInputSHA256':S(p),'actualSourceV':len(s['P']),'actualSourceT':n,'actualEligibleCommonAdjacencyEdges':C,'actualExcludedOriginalSourceEdgeCountsByReason':dict(stats),'actualNativeSourceDegenerateTriangleCount':len(deg),'actualTrianglesWithEligiblePair':len(cnt),'actualEligibleAdjacencyMaxDegree':max(cnt.values()),'actualUsefulUVShapeEdgeCount':int(uv),'actualUsefulUVShapeEdgeFraction':float(uv/C),'actualFixedProspectiveMatchedPairCount':K,'actualZeroObjectiveSourceGraphFeasible':ok,'actualMILPSolverStatus':int(f.status),'actualMILPSolverMessage':f.message,'actualSourceQualificationWallSeconds':time.monotonic()-t,'actualSourceQualificationPass':bool(ok and uv/C>=c['minimumActualSourceGraphUsefulUVPairFraction'])}
    print(k,r[k],flush=True);del f
 out={'scope':'Source-only true sanitized native triangle adjacency qualification. Original known native polygon identity or truth-pair membership never opened; actual triangulated faculty, exact directed shared raw edge, 4 distinct source vertices, nondegenerate source triangles, same original native material and continuous native UV corners. K floor45% actual triangle count; zero-objective binary matching checks graph feasibility only, no selected pairs kept or candidate scoring, no actual truth count/labels used in K or selection. UV informative edge ratio guard.','actualSourceQualificationLockSHA256':S(D/'source-prequalification-lock.sha256'),'actualInputLineageSHA256':S(D/'source-lineage.json'),'roles':r,'actualAllSourcesQualified':all(v['actualSourceQualificationPass']for v in r.values())}
 (D/'qualification.json').write_text(json.dumps(out,indent=2)+'\n')
