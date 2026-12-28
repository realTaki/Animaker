"""Post-freeze actual native head geometry BVH metrics, Blender CPU exact triangle nearest."""
import json,sys,argparse,hashlib,time
from pathlib import Path
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree
R=Path(__file__).resolve().parent
sys.path.insert(0,str(R))
from glb_io import read,head,sha,EXPECTED,PROTOCOL
W=[0.,.13,.29,.48,.67,.86,1.]
def tree(P,F):return BVHTree.FromPolygons(P.tolist(),F.astype(int).tolist(),all_triangles=True)
def dist(T,X):
 a=[]
 for p in X:
  q,n,i,d=T.find_nearest(Vector(p.tolist()))
  if i is None:raise ValueError('BVH nearest failed')
  a.append(float(d))
 return np.asarray(a)
def stat(x):return dict(count=len(x),rmsMm=float(np.sqrt(np.mean(x*x))*1000),meanMm=float(np.mean(x)*1000),p95Mm=float(np.quantile(x,.95)*1000),maxMm=float(np.max(x)*1000))
def samples(P,F,seed):
 rng=np.random.default_rng(seed);T=P[F];a=np.linalg.norm(np.cross(T[:,1]-T[:,0],T[:,2]-T[:,0]),axis=1);idx=rng.choice(len(F),12000,p=a/a.sum())
 # deterministic area sampling on actual source/candidate posed geometry.
 u=rng.random(len(idx));v=rng.random(len(idx));s=np.sqrt(u);Q=T[idx];return (1-s[:,None])*Q[:,0]+(s*(1-v))[:,None]*Q[:,1]+(s*v)[:,None]*Q[:,2]
def bary(q,t):
 a,b,c=np.asarray(t,float);v=b-a;w=c-a;r=q-a;vv=v@v;ww=w@w;vw=v@w;den=vv*ww-vw*vw
 if den<=1e-25:raise ValueError('degenerate candidate map triangle')
 x=(ww*(r@v)-vw*(r@w))/den;y=(vv*(r@w)-vw*(r@v))/den;k=np.clip([1-x-y,x,y],0,1);return k/np.sum(k)
def query_map(T,P,F,X):
 ids=[];weights=[]
 for v in X:
  q,n,i,d=T.find_nearest(Vector(v.tolist()))
  if i is None:raise ValueError('candidate BVH map failed')
  ids.append(i);weights.append(bary(np.asarray(q),P[F[i]]))
 return F[np.asarray(ids)],np.asarray(weights)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--source',required=True,type=Path);ap.add_argument('--cage',required=True,type=Path);a=ap.parse_args(sys.argv[sys.argv.index('--')+1:])
 fr=json.load(open(R/'candidate'/'freeze.json'));assert sha(a.source)==EXPECTED and sha(a.cage)==PROTOCOL['cage_sha256'];assert all(sha(R/k)==v for k,v in fr['files'].items())
 j,b=read(a.source);node,pr,A,FI,T=head(j,b);P=A['POSITION'].astype(float);D=T['POSITION'].astype(float);FI=FI.astype(int);c=json.load(open(a.cage));loops=pr['extras']['realMeshEdgeLoops'];groups={k:np.unique(np.array(v).ravel()) for k,v in loops.items()}
 oral=groups['Oral.seam'];moved=np.flatnonzero(np.linalg.norm(D,axis=1)>1e-10);oral_query=np.unique(np.r_[oral,moved]);out=R/'evaluation';out.mkdir(exist_ok=True)
 result={'freezeSHA256':sha(R/'candidate'/'freeze.json'),'sourceLoopCounts':{k:len(v) for k,v in groups.items()},'oralMotionQueryCount':len(oral_query),'actualMovedSourceVertices':len(moved),'arms':{}}
 for arm in 'AB':
  t0=time.monotonic();jj,bb=read(R/'candidate'/f'{arm}-actual.glb');n,p,AA,FF,TT=head(jj,bb);Q=AA['POSITION'].astype(float);d=TT['POSITION'].astype(float);FF=FF.astype(int)
  tq=tree(Q,FF);ids,w=query_map(tq,Q,FF,P[oral_query]);Dq=np.einsum('ij,ijk->ik',w,d[ids]);err=np.linalg.norm(Dq-D[oral_query],axis=1)
  uv={}
  for k in ['TEXCOORD_0','TEXCOORD_1','COLOR_0']:
   qv=np.einsum('ij,ijk->ik',w,AA[k][ids]);v=np.linalg.norm(qv-A[k][oral_query],axis=1)
   uv[k]=dict(count=len(v),rms=float(np.sqrt(np.mean(v*v))),p95=float(np.quantile(v,.95)),max=float(v.max()))
  E=set(tuple(sorted(e)) for f in FF for e in zip(f,np.roll(f,-1)));kd=KDTree(len(Q))
  for i,v in enumerate(Q):kd.insert(Vector(v.tolist()),i)
  kd.balance()
  mapped=np.array([kd.find(Vector(v.tolist()))[1] for v in P[:2240]],int)
  ring_metrics={};total=0
  for name,rs in c['loops'].items():
   rows=[]
   for ring in rs:
    rr=mapped[ring];good=[tuple(sorted((int(i),int(k)))) in E for i,k in zip(rr,np.roll(rr,-1))]
    cycle=bool(len(set(rr.tolist()))==len(rr) and all(good));total+=int(cycle)
    rows.append(dict(originalCount=len(ring),mappedUnique=len(set(rr.tolist())),edgesRetained=int(sum(good)),completeCycle=cycle))
   ring_metrics[name]=rows
  per=[];glob=[]
  for z in W:
   pp=P+z*D;qq=Q+z*d;Tq=tree(qq,FF);region={k:stat(dist(Tq,pp[v])) for k,v in groups.items()}
   per.append(dict(weight=z,regions=region))
   if z in [0.,.48,1.]:
    Tp=tree(pp,FI);pS=samples(pp,FI,741);qS=samples(qq,FF,742);d1=dist(Tq,pS);d2=dist(Tp,qS);glob.append(dict(weight=z,sourceToCandidate=stat(d1),candidateToSource=stat(d2),symmetricRMSMm=float(np.sqrt((np.mean(d1*d1)+np.mean(d2*d2))/2)*1000)))
  posed=[q for q in per if q['weight']>0]
  result['arms'][arm]=dict(actualGLBSHA256=sha(R/'candidate'/f'{arm}-actual.glb'),actualV=len(Q),actualT=len(FF),semanticCompleteCycles=total,semanticTotalCycles=sum(len(x) for x in c['loops'].values()),directEdgeRetentionByRing=ring_metrics,oralDisplacementField=stat(err),oralSourceUVAndColor=uv,sourceSemanticPosed=per,meanPosedOralNearestRMSMm=float(np.mean([x['regions']['Oral.seam']['rmsMm'] for x in posed])),meanOtherSemanticNearestRMSMm=float(np.mean([x['regions'][k]['rmsMm'] for x in posed for k in groups if k!='Oral.seam'])),bidirectionalGlobal=glob,meanGlobalRMSMm=float(np.mean([x['symmetricRMSMm'] for x in glob])),secs=time.monotonic()-t0)
  print(arm,{k:v for k,v in result['arms'][arm].items() if k in ['semanticCompleteCycles','oralDisplacementField','meanPosedOralNearestRMSMm','meanOtherSemanticNearestRMSMm','meanGlobalRMSMm','secs']},flush=True)
 (out/'bvh-result.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':main()
