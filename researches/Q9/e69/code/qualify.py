"""Actual artist 1.0→1.1 F profile source qualification. Target neutral polygon/position plus shape KEY LABELS only extracted; source author old delta fields for support qualification."""
from pathlib import Path
import sys,hashlib,json,collections,numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
S=Path('${ANIMAKE_AUTHORIZED_SIROINO_SOURCE_ROOT}');sys.path[:0]=[str(S)]
from donor_probe import FBX,text,properties,polies,components,raw_zip,patch_assets,mesh_data
D=Path(__file__).resolve().parent;A=raw_zip('akane_ver1.0.zip','F_akane.fbx');B=patch_assets()[0]['F_akane.fbx'];sha=lambda b:hashlib.sha256(b).hexdigest()
assert sha(A)=='fd8f84d4a60162ea809332a4798eef13f00d5e7bcba65ae68e299b4d3cd90c26'and sha(B)=='d92a6d8d03b663bfc09d9867fb8afb6913b3b148b7da63a50b508098e728dbb5'
def target_neutral(raw):
 f=FBX(raw);objs={x.props[0]:x for x in f.tree('Objects').kids if x.props and isinstance(x.props[0],int)};inc=collections.defaultdict(list)
 for n in f.tree('Connections').kids:
  if n.name=='C'and len(n.props)>=3 and all(isinstance(x,int)for x in n.props[1:3]):inc[n.props[2]].append(n.props[1])
 def kids(i,k,s=None):return [objs[j]for j in inc[i]if j in objs and objs[j].name==k and(s is None or text(objs[j].props[2])==s)]
 m=next(x for x in objs.values()if x.name=='Model'and text(x.props[1])=='Body');g=kids(m.props[0],'Geometry','Mesh')[0];p=properties(m)
 P=Rotation.from_euler('xyz',p.get('Lcl Rotation',[0,0,0]),degrees=True).apply(g.value('Vertices').reshape(-1,3)*np.array(p.get('Lcl Scaling',[1,1,1])))+np.array(p.get('Lcl Translation',[0,0,0]));F=polies(g.value('PolygonVertexIndex'));T=np.array([[q[0],q[j],q[j+1]]for q in F for j in range(1,len(q)-1)])
 # No target Shape Vertices attribute requested or used, labels only.
 K=[text(c.props[1])for b in kids(g.props[0],'Deformer','BlendShape')for c in kids(b.props[0],'Deformer','BlendShapeChannel')]
 return P,F,T,K
a0=mesh_data(A)['Body'];a=a0['P'];b,F,T,K=target_neutral(B);assert set(K)==set(a0['shapes'])and len(K)==401
tree=cKDTree(a);di,i=tree.query(b);U=di>1e-6;sites=tree.query_ball_point(b,1e-6)
oldD=np.stack(list(a0['shapes'].values()));m=[x for x in sites if len(x)>1];tie=max(float(np.linalg.norm(oldD[:,x[0],:][:,None,:]-oldD[:,x,:],axis=2).max())for x in m);assert tie==0 and U.sum()==76
adj=collections.defaultdict(set)
for f in F:
 for x,y in zip(f,np.roll(f,1)):adj[int(x)].add(int(y));adj[int(y)].add(int(x))
left=set(np.flatnonzero(U).tolist());gs=[];bs=[]
while left:
 u=min(left);left.remove(u);v={u};todo=[u]
 while todo:
  k=todo.pop()
  for t in adj[k]&left:left.remove(t);v.add(t);todo.append(t)
 boundary=sorted(set.union(*(adj[k]for k in v))-v);vs=sorted(v);assert not U[boundary].any();bs.extend(boundary)
 gs.append({'unknownRows':len(vs),'actualRetainedBoundaryRows':len(boundary),'actualTargetUnknownIds':vs,'actualTargetBoundaryIds':boundary,'actualUnknownBoundsMM':(np.vstack((b[vs].min(0),b[vs].max(0)))*1000).tolist()})
ix=np.unique(bs);krec=[]
for k,d in a0['shapes'].items():
 z=np.linalg.norm(d[i[ix]],axis=1)*1000
 if z.max()>.05:krec.append({'knownOldNativeKey':k,'actualOldKnownBoundaryMaxDeltaMM':float(z.max()),'actualOldBoundaryRowsGT005MM':int((z>.05).sum())})
r={'actualOriginalAuthorF10FBXSHA':sha(A),'actualOriginalAuthorF11FBXSHA':sha(B),'actualOldSourceVT':[len(a),len(a0['T'])],'actualNewSourceVT':[len(b),len(T)],'actualNativeCommonKeyCount':len(K),'exactKnownRestPositionLimitMM':.001,'actualTargetNearestOldOriginWithin1um':int((~U).sum()),'actualNearestOldSourcePositionResidualMMQuantile':np.percentile(di,[0,25,50,75,90,95,99,100]).tolist(),'nearestRestPositionResidualUnits':'meters; multiply by 1000 for mm','actualExactPositionCandidateMultiplicity':dict(zip(map(str,np.unique([len(x)for x in sites],return_counts=True)[0]),map(int,np.unique([len(x)for x in sites],return_counts=True)[1]))),'actualKnownOldNativeDPTieMaxMM':tie*1000,'actualUnknownNativeRows':int(U.sum()),'actualTargetUnknownGroupsByOriginalPolygonEdgeConnectivity':gs,'actualSupportedUnknownTargetRows':sum(g['unknownRows']for g in gs if g['actualRetainedBoundaryRows']),'actualUnsupportedUnknownTargetRows':sum(g['unknownRows']for g in gs if not g['actualRetainedBoundaryRows']),'actualUniqueKnownBoundaryRows':len(ix),'actualOldSourceNonzeroBoundaryFunctions':sorted(krec,key=lambda x:-x['actualOldKnownBoundaryMaxDeltaMM']),'scope':'Actual two original creator revision FBX F profiles. Source old authored delta values used only for support qualification. The earlier exploratory full parser inventory reported counts and neutral correspondence only; target shape Vertex values not used, inspected or compared; this repeat uses dedicated target neutral/labels accessor only. No candidate/render/evaluation.'}
r['actualNearestOldSourcePositionResidualMMQuantile']=(np.asarray(r['actualNearestOldSourcePositionResidualMMQuantile'])*1000).tolist();r['nearestRestPositionResidualUnits']='millimeters'
(D/'source-qualification.json').write_text(json.dumps(r,indent=2)+'\n');print(sha((D/'source-qualification.json').read_bytes()));print({k:r[k]for k in ('actualOriginalAuthorF10FBXSHA','actualOriginalAuthorF11FBXSHA','actualTargetNearestOldOriginWithin1um','actualSupportedUnknownTargetRows','actualUnsupportedUnknownTargetRows','actualUniqueKnownBoundaryRows','actualOldSourceNonzeroBoundaryFunctions')})
