"""Descriptive post-result original-chart geometric boundary-distance groups, no layouts/solves."""
from source import *
from collections import deque
r=J(D/'result.json');q=J(D/'qualification.json');out={}
for c in cfg()['charts']:
 role=c['id'];f=D/'private-source'/f'{role}.npz';assert S(f)==q['roles'][role]['actualPrivateChartInputSHA256'];x=np.load(f);P=x['P'].astype(float);I=x['I'];area=np.linalg.norm(np.cross(P[I][:,1]-P[I][:,0],P[I][:,2]-P[I][:,0]),axis=1)*.5
 d=np.full(len(P),-1,int);q0=deque(x['loop'].tolist());d[x['loop']]=0;ip=x['weightsIndptr'];ij=x['weightsIndices']
 while q0:
  v=q0.popleft()
  for j in ij[ip[v]:ip[v+1]]:
   if d[j]<0:d[j]=d[v]+1;q0.append(int(j))
 assert d.min()>=0;dist=d[I].min(1);vals={}
 for a in 'AB':
  p=D/'private-evaluation'/f'{role}-{a}.npz';assert S(p)==r['roles'][role][a]['actualVisualArraySHA256'];z=np.load(p);vals[a]={'c':z['conformalLog'],'a':z['absAreaLog']}
 groups=[]
 for label,select in [('touch_boundary',dist==0),('near_boundary_1to2_graph_steps',(dist>=1)&(dist<=2)),('interior_3plus_graph_steps',dist>=3)]:
  assert select.any();groups.append({'scope':label,'actualOriginalTriangles':int(select.sum()),'source3DAreaFraction':float(area[select].sum()/area.sum()),'actualAWeightedConformalLogMean':float(np.average(vals['A']['c'][select],weights=area[select])),'actualBWeightedConformalLogMean':float(np.average(vals['B']['c'][select],weights=area[select])),'actualAWeightedAbsAreaLogMean':float(np.average(vals['A']['a'][select],weights=area[select])),'actualBWeightedAbsAreaLogMean':float(np.average(vals['B']['a'][select],weights=area[select]))})
 extremes={}
 for a,z in vals.items():
  i=int(np.argmax(z['c']));extremes[a]={'actualOriginalFaceID':int(x['sourceFaceIDs'][i]),'actualAllCornersBoundary':bool(np.all(d[I[i]]==0)),'actualOriginalCornerGraphDistanceFromBoundary':d[I[i]].tolist(),'actualConformalLogMax':float(z['c'][i])}
 out[role]={'groups':groups,'actualOriginalAreaFractionImprovedConformal':float(area[vals['B']['c']<vals['A']['c']].sum()/area.sum()),'actualOriginalAreaFractionWorseAbsAreaLog':float(area[vals['B']['a']>vals['A']['a']].sum()/area.sum()),'actualWorstConformalFace':extremes}
dump(D/'boundary-distortion-diagnostic.json',{'scope':'Descriptive after frozen actual chart evaluation only; same original native chart geometry, graph distances from original fixed boundary and actual written UV per-face distortion; no new UV solve, source geometry or gate change.','actualOriginalResultSHA256':S(D/'result.json'),'roles':out});print(out)
