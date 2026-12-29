"""Only actual sanitized triangles and corner attribute evidence; no native source/producer/truth loader."""
from pathlib import Path
import hashlib,json,time,os
import numpy as np
from scipy.optimize import milp,Bounds
from edges import eligible
from qualify import constraints
D=Path(__file__).parent;S=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def para(q):
 edges=np.roll(q,-1,axis=0)-q;n=np.linalg.norm(edges,axis=1)
 return float(np.clip(2*np.linalg.norm(q[0]+q[2]-q[1]-q[3])/max(n.sum(),1e-12),0,1))
def opp(q):
 e=np.roll(q,-1,axis=0)-q;l=np.linalg.norm(e,axis=1)
 if l.min()<1e-12:return 1.
 x=e/l[:,None]
 return float(np.mean([np.arccos(np.clip(-x[0]@x[2],-1,1)),np.arccos(np.clip(-x[1]@x[3],-1,1))])/np.pi)
def score_edges(mesh,edges,c):
 P=mesh['P'];T=mesh['T'];nraw=np.cross(P[T[:,1]]-P[T[:,0]],P[T[:,2]]-P[T[:,0]]);area=np.linalg.norm(nraw,axis=1);N=nraw/np.maximum(area[:,None],1e-20)
 ga=[];uv=[];terms=[]
 for i,j,q,u,good,diag,other in edges:
    h=float(np.arccos(np.clip(N[i]@N[j],-1,1))/np.pi);pc=para(P[q]);oc=opp(P[q]);ab=float(np.clip(abs(np.log(area[i]/area[j]))/np.log(4),0,1))
    a=c['geometryHingeWeight']*h+c['geometryDiagonalMidpointWeight']*pc+c['geometryOppositeEdgeDirectionWeight']*oc+c['geometryTriangleAreaBalanceWeight']*ab
    b=c['UVQuadDiagonalMidpointWeight']*para(u)+c['UVQuadOppositeEdgeDirectionWeight']*opp(u)if good else a
    ga.append(a);uv.append(b);terms.append((h,pc,oc,ab,good))
 return np.asarray(ga),np.asarray(uv),np.asarray(terms)
def solve(c,k,arm,Y,edges,G,U,terms,mesh,K,output):
 n=len(mesh['T']);E=len(Y);a=G if arm=='A'else c['BGeometricCostWeight']*G+c['BUVCostWeight']*U
 # Unsupported UV gives U==A and B==A. Identical graph/cardinality and numerical tie preference.
 score=a+c['objectiveSanitizedRowRankTieEpsilon']*np.arange(E)/max(E,1)
 t=time.monotonic();s=milp(score,integrality=np.ones(E),bounds=Bounds(np.zeros(E),np.ones(E)),constraints=constraints(n,Y,K),options={'time_limit':c['solverWallLimitSecondsEach'],'mip_rel_gap':c['solverRequiredRelativeMIPGap'],'threads':c['matchingThreadLimit']});sec=time.monotonic()-t
 status={'actualSolverStatus':int(s.status),'actualSolverMessage':s.message,'actualSolveWallSeconds':sec,'actualMIPGap':float(s.mip_gap)if getattr(s,'mip_gap',None)is not None and np.isfinite(s.mip_gap)else None,'actualMIPNodeCount':int(s.mip_node_count)if getattr(s,'mip_node_count',None)is not None else None,'actualKRequired':K,'actualSharedCandidateEdges':E}
 if s.x is None:return {**status,'actualCandidateCreated':False,'actualSolverAcceptance':False}
 ids=np.flatnonzero(s.x>.5)
 if len(ids)!=K or len(np.unique(Y[ids]))!=2*K or float(np.max(abs(s.x-np.round(s.x))))>1e-6:return {**status,'actualCandidateCreated':False,'actualSolverAcceptance':False}
 # Output group metadata only; both source triangles and all source physical attributes remain exactly as observed.
 v=Y[ids];quad=np.asarray([edges[i][2]for i in ids]);uvq=np.asarray([edges[i][3]for i in ids]);diag=np.asarray([edges[i][5]for i in ids]);other=np.asarray([edges[i][6]for i in ids]);use=np.asarray([edges[i][4]for i in ids],bool)
 assert np.all(np.sort(quad,axis=1)[:,1:]!=np.sort(quad,axis=1)[:,:-1])
 f=output/f'{k}-{arm}.npz';np.savez_compressed(f,pairs=v,perimeter=quad,originalSharedEdge=diag,oppositeVertices=other,originalUVPerimeter=uvq,geometryCost=G[ids],UVShapeCost=U[ids],actualUsefulUVShape=use)
 return {**status,'actualCandidateCreated':True,'actualCandidateMetadataSHA256':S(f),'actualSolverAcceptance':bool(s.status==0 and getattr(s,'mip_gap',np.inf)<=c['solverRequiredRelativeMIPGap']+1e-12),'actualSelectedPairCount':len(ids),'actualSelectedUniqueTriangleCount':len(np.unique(v)),'actualMeanGeometricCost':float(G[ids].mean()),'actualMeanUVShapeCost':float(U[ids].mean()),'actualMeanCompositeCost':float(a[ids].mean()),'actualSelectedUsefulUVPairCount':int(use.sum())}
if __name__=='__main__':
 for line in (D/'prereg.sha256').read_text().splitlines():
    h,p=line.split(maxsplit=1);assert S(D/p)==h
 c=json.load(open(D/'fit-config.json'));O=D/'candidate-metadata';O.mkdir(exist_ok=False);roles={}
 for k,v in c['inputs'].items():
    f=D/v['path'];assert S(f)==v['sha256'];mesh=np.load(f);assert set(mesh.files)=={'P','T','UV','N','M'}
    start=time.monotonic();E,stats,deg=eligible(mesh,c['minimumTriangleNormalArea2M2'],c['sourceUVEdgeCoordinateContinuityTolerance'],c['sourceUVUsefulArea2NormalizedThreshold'])
    Y=np.asarray([x[:2]for x in E],int);G,U,terms=score_edges(mesh,E,c);K=int(len(mesh['T'])*c['matchedPairFractionOfActualTriangles']);assert np.isfinite(G).all()and np.isfinite(U).all()and np.all((G>=0)&(G<=1+1e-12))and np.all((U>=0)&(U<=1+1e-12))
    role={'actualInputSHA256':S(f),'actualKFromTriangleCount':K,'actualSharedEligibleEdges':len(E),'actualSharedCostPreparationWallSeconds':time.monotonic()-start,'arms':{}}
    for a in ('A','B'):
       r=solve(c,k,a,Y,E,G,U,terms,mesh,K,O);role['arms'][a]=r;print(k,a,r,flush=True)
    roles[k]=role
 (D/'fit-result.json').write_text(json.dumps({'scope':'Same actual shuffled admitted source facets and corner attrs. A/B fixed same K from actual triangle count and same one MILP sparse matching per role. A geometric coherence/hinge and B added chart UV shape. Output pair/perimeter/retained diagonal metadata only, no vertex/triangle/normal/material changes. No producer, native original polygon IDs or source truth read by fitter.','actualPreregSHA256':S(D/'prereg.sha256'),'actualFitConfigSHA256':S(D/'fit-config.json'),'roles':roles},indent=2)+'\n')
