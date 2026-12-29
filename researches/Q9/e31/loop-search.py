"""One locked actual source grid/closed shell loop search, no construction or fit."""
from source import *
from collections import defaultdict,deque
g,p,pr,raw,sel=source();P,F=p.points,p.triangles
nu,nv=52,48;W=nu+1;K=W*(nv+1);nouter=nu*nv*2
assert pr['extras']['outerCount']==nouter*3 and len(F)==2*nouter+nu*4 and len(P)==2*K+4*W
expected=[]
for j in range(nv):
 for i in range(nu):
  k=j*W+i;expected.extend([[k,k+1,k+W],[k+1,k+W+1,k+W]])
expected=np.array(expected);assert np.array_equal(F[:nouter],expected) and np.array_equal(F[nouter:2*nouter],expected[:,[0,2,1]]+K)
Q,inv=np.unique(np.round(P,7),axis=0,return_inverse=True);f=inv[F];edges=defaultdict(list)
for k,t in enumerate(f):
 for a,b in zip(t,np.roll(t,-1)):
  e=tuple(sorted([int(a),int(b)]));edges[e].append((k,int(a),int(b)))
assert all(len(v)==2 and v[0][1:]==v[1][1:][::-1]for v in edges.values())
adj=[[]for _ in f]
for e,((x,*_),(y,*_)) in edges.items():adj[x].append((y,e));adj[y].append((x,e))
def cross2(a,b,c):
 v=b-a;w=c-a;return v[0]*w[1]-v[1]*w[0]
def crossings(xy):
 n=len(xy);k=0
 for i in range(n):
  a,b=xy[i],xy[(i+1)%n]
  for j in range(i+2,n):
   if (j+1)%n==i:continue
   c,d=xy[j],xy[(j+1)%n]
   k+=bool(cross2(a,b,c)*cross2(a,b,d)<0 and cross2(c,d,a)*cross2(c,d,b)<0)
 return k
def components(cut):
 seen=np.zeros(len(f),bool);out=[]
 for i in range(len(f)):
  if seen[i]:continue
  todo=[i];seen[i]=True;v=[]
  for k in todo:
   v.append(k)
   for j,e in adj[k]:
    if not seen[j] and e not in cut:seen[j]=True;todo.append(j)
  out.append(np.array(v))
 return out
roster=[]
for layer in range(2):
 for j in range(nv+1):
  roster.append((f'layer{layer}-row{j:02}',np.array([layer*K+j*W+i for i in range(nu)])))
for i in range(nu):
 roster.append((f'meridian{i:02}',np.array([j*W+i for j in range(nv+1)]+[K+j*W+i for j in range(nv,-1,-1)])))
assert len(roster)==150
rows=[];sourcefaces=set(sel.tolist());centroid=P[F].mean(1)
for name,rawids in roster:
 v=inv[rawids];pair=[tuple(sorted([int(a),int(b)]))for a,b in zip(v,np.roll(v,-1))]
 adjacency=len(set(v))==len(v) and all(e in edges for e in pair)
 x=P[rawids];xy=x[:,:2];center=(xy.min(0)+xy.max(0))/2;theta=np.arctan2(xy[:,1]-center[1],xy[:,0]-center[0]);delta=np.angle(np.exp(1j*(np.roll(theta,-1)-theta)));sg=int(np.sign(delta.sum()));projected=bool(abs(abs(delta.sum())-2*np.pi)<1e-7 and sg!=0 and np.all(delta*sg>0)and crossings(xy)==0)
 local=bool(x[:,2].min()>=.045 and x[:,2].max()<=.09 and x[:,1].max()<=.13)
 cc=components(set(pair))if adjacency else []
 diskCandidates=[]
 for c in cc:
  e=set(c.tolist());n=len(c);v0=np.unique(f[c]);ee=np.sort(np.concatenate([f[c][:,[0,1]],f[c][:,[1,2]],f[c][:,[2,0]]]),axis=1);uniq,count=np.unique(ee,axis=0,return_counts=True)
  b=set(map(tuple,uniq[count==1]));disk=bool(len(v0)-len(uniq)+n==1 and b==set(pair)and len(b)==len(pair) and 300<=n<=1000 and np.mean(centroid[c,2]>=.045)>=.95 and P[F[c],1].max()<=.13)
  if disk:diskCandidates.append({'faces':int(n),'jaccardWithOriginalCentroidDistrict':len(e&sourcefaces)/len(e|sourcefaces)})
  # Face graph contains closed shell unless this test actually split it. Do not treat the whole shell as disk.
  if len(cc)<=1:break
 if len(cc)<=1:diskCandidates=[]
 passed=bool(adjacency and local and projected and diskCandidates)
 rows.append({'id':name,'actualRawNativeLoopStationVertices':len(rawids),'actualPhysicalUniqueVertices':len(set(v)),'allActualEdgesDirectedOppositeAtSource':bool(adjacency),'actualBoundaryZRangeMm':(np.array([x[:,2].min(),x[:,2].max()])*1000).tolist(),'actualBoundaryYMaxMm':float(x[:,1].max()*1000),'actualToeLocal':local,'actualXYProperCrossings':crossings(xy),'actualPolarReverseOrZeroSteps':int(np.count_nonzero(delta*sg<=0)),'actualSimpleMonotonicXY':projected,'actualFaceGraphComponentSizesAfterCut':[len(x)for x in cc],'actualQualifiedDiskCases':diskCandidates,'qualified':passed})
res={'scope':'Single approved prefit repair; exact native source authored grid closed row and shell meridian parameter paths, no sorting/cut interpolation, no fitted or held surface.','actualSourceSHA256':S(P0),'actualNativeIndicesMatchGridAndReversedInnerExact':True,'actualRawNativeVertices':len(P),'actualSourceWeldedVertices':len(Q),'actualSourceT':len(F),'actualSourcePhysicalEdges':len(edges),'actualNativeShellEuler':len(Q)-len(edges)+len(F),'actualOuterT':nouter,'actualInnerT':nouter,'actualClosingRimT':len(F)-2*nouter,'actualSearchDenominator':len(rows),'actualAllNativeOppositeDirectedLoops':sum(x['allActualEdgesDirectedOppositeAtSource']for x in rows),'actualToeLocalLoops':sum(x['actualToeLocal']for x in rows),'actualSimpleMonotonicXYLoops':sum(x['actualSimpleMonotonicXY']for x in rows),'actualSeparatingLoops':sum(len(x['actualFaceGraphComponentSizesAfterCut'])>1 for x in rows),'actualQualifiedLoops':sum(x['qualified']for x in rows),'actualRows':rows,'disposition':'No fitting until qualified real authored loop; qualification only.'}
(D/'loop-search-result.json').write_text(json.dumps(res,indent=2)+'\n')
print({k:v for k,v in res.items()if k!='actualRows'})
