"""Actual original CC0 Akane PC body extraction from already verified source FBX.
Private source only: read geometry, original exact skin bind and actual native weights.
No source hole filling or fit. Native NaN weights flagged and local scope must exclude."""
from pathlib import Path
import sys,hashlib,json,collections
import numpy as np
from scipy.spatial import cKDTree
sys.path.insert(0,'${ANIMAKE_CC0_SOURCE_ROOT}')
from donor_probe import patch_assets,mesh_data,FBX,text,properties,polies
D=Path(__file__).parent;raw=patch_assets()[0]['PC_akane.fbx'];sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();rawsha=hashlib.sha256(raw).hexdigest();assert rawsha=='6dc8bfd74835e482f625a6a27843d2780a898153fef5a0a51de060bfe476e926'
f=FBX(raw);obs={int(x.props[0]):x for x in f.tree('Objects').kids if x.props and isinstance(x.props[0],int)};inc=collections.defaultdict(list);out=collections.defaultdict(list)
for x in f.tree('Connections').kids:
 if x.name=='C' and len(x.props)>=3 and all(isinstance(i,int)for i in x.props[1:3]):
  a,b=x.props[1:3];inc[b].append(a);out[a].append(b)
geom=next(i for i,g in obs.items()if g.name=='Geometry'and text(g.props[2])=='Mesh'and any(obs[j].name=='Model'and text(obs[j].props[1])=='SiroinoSotai_PC'for j in out[i]if j in obs));g=obs[geom];model=next(obs[j]for j in out[geom]if j in obs and obs[j].name=='Model');P=g.value('Vertices').reshape(-1,3)
polys=polies(g.value('PolygonVertexIndex'));F=np.array([[q[0],q[j],q[j+1]]for q in polys for j in range(1,len(q)-1)],int);assert F.shape==(16732,3) and len(P)==8435
skin=next(i for i in inc[geom]if i in obs and obs[i].name=='Deformer'and text(obs[i].props[2])=='Skin');cs=[i for i in inc[skin]if i in obs and obs[i].name=='Deformer'and text(obs[i].props[2])=='Cluster'];names=[];B=[];T=[];W=np.zeros((len(P),len(cs)));js=[]
for q,c in enumerate(cs):
 x=obs[c];bn=next(i for i in inc[c]if i in obs and obs[i].name=='Model');js.append(bn);names.append(text(obs[bn].props[1]));B.append(x.value('TransformLink').reshape(4,4).T);T.append(x.value('Transform').reshape(4,4).T);W[x.value('Indexes'),q]=x.value('Weights')
B=np.array(B);X=B@np.array(T);assert np.linalg.norm(X-X[0],axis=(-1,-2)).max()<1e-6
Pworld=P@X[0,:3,:3].T+X[0,:3,3]
d=mesh_data(raw)['SiroinoSotai_PC'];assert np.array_equal(F,d['T']);assert np.max(abs(Pworld-d['P']))<5e-7
parent=[]
for j in js:
 k=next((i for i in out[j]if i in js),None);parent.append(js.index(k)if k is not None else -1)
assert len(B)==107
finite=np.isfinite(W).all(1);invalid=np.flatnonzero(~finite)
# Source skin clusters have individually NaN cells, not empty synthetic weights. 
# Compare original scaled Siroino registered source as an explicitly related shape.
base=np.load('${ANIMAKE_SIROINO_SOURCE_AUDIT_ROOT}/PC-source-private.npz');P0=base['P'];F0=base['F'];dist,ind=cKDTree(P0*1.1).query(Pworld);valid=dist<1e-4
S=np.sort(F0,axis=1);sset=set(map(tuple,S.astype(int)));same=sum(tuple(sorted(ind[f]))in sset for f in F if valid[f].all())
n0=list(base['joints']);jw={n:names.index(n)for n in n0 if n in names}
shoulder=(Pworld[:,0]>=.035)&(Pworld[:,0]<=.23)&(Pworld[:,1]>=.93)&(Pworld[:,1]<=1.19)
matched=shoulder&valid&finite
W0=base['W'];common=list(jw);aa=np.array([jw[n]for n in common]);bb=np.array([n0.index(n)for n in common]);mm=matched&np.isfinite(W0[ind]).all(1)
U=ind[mm];dw=np.max(np.abs(W[mm][:,aa]-W0[U][:,bb]))if len(U)else None
np.savez_compressed(D/'native-akane-private.npz',P=Pworld,F=F,W=W,bind=B,parent=np.asarray(parent),joints=np.asarray(names),validWeightRows=finite,sourceVertexMapToSiroino=ind,sourceMapDistanceM=dist)
res={'originalFBXSHA256':rawsha,'privateNPZSHA256':sha(D/'native-akane-private.npz'),'license':'CC0 creator source https://booth.pm/ja/items/8861598; external SDK/clothing trademarks not included, body geometry only','bodyNativeV':len(P),'bodyNativeT':len(F),'native107JointBindConsistencyM':float(np.linalg.norm(X-X[0],axis=(-1,-2)).max()),'actualWorldSourceReadbackMaxDeltaM':float(np.max(abs(Pworld-d['P']))),'actualSourceInvalidWeightRows':len(invalid),'invalidWeightBoundsM':[Pworld[invalid].min(0).tolist(),Pworld[invalid].max(0).tolist()],'shoulderRegionRawV':int(shoulder.sum()),'shoulderRegionInvalidWeightRows':int((shoulder&~finite).sum()),'actualNativeMaxInfluences':int((W[finite]>0).sum(1).max()),'finiteWeightSumMinMax':[float(W[finite].sum(1).min()),float(W[finite].sum(1).max())],'actualShoulderSharedScaledSiroinoMatchedVertices':int(matched.sum()),'nativeShoulderScaledSourceMaxDistanceMm':float(dist[matched].max()*1000),'actualShoulderMatchedWeightRows':int(mm.sum()),'actualCommonShoulderWeightMaxDelta':float(dw),'wholeApproximatelyCorrespondingFaces':same,'scaledComparisonToleranceMm':.1,'scope':'Original CC0 Akane native source body geometry and exact 107-joint skin; old Siroino scaled shape comparison not independent anatomy. Actual local weight finite qualification; no hidden native target interior released to fitter or source modification.'}
(D/'native-akane-receipt.json').write_text(json.dumps(res,indent=2)+'\n');print(json.dumps(res,indent=2))
