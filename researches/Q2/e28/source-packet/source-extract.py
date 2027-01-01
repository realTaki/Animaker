"""Authorized CC0 Akane PC1.1 actual native excerpt for Q2/e28.
Own original neutral source author arrays, fixed roster from historical Q2/e20/e22.
Store source-known actual pose except target glint Z, independently held Z-only file.
No target values printed/inspected, no candidate generation."""
import argparse, pathlib, hashlib, json, collections, sys, zipfile, tarfile, numpy as np
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--source-root',required=True,type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args();S=a.source_root.resolve();D=a.out.resolve()
sys.path.insert(0,str(S));from inspect_fbx import FBX,text,properties,polies
SOURCE='6dc8bfd74835e482f625a6a27843d2780a898153fef5a0a51de060bfe476e926'
ARCHIVE='26b728809cccd7aa3e8c7746a5b0a4c0dd6528cd22b1e80da375bc14348bed36'
KEYS=('PUPIL_right','PUPIL_top','PUPIL_under','EYE_close')
IDS=(0,2,3,5,8,9,13,14,17,18,31,34,35,52)
def hf(p):
 with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def ah(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
assert hf(S/'private/Akane_1.1_patch.zip')==ARCHIVE
assert hf(S/'inspect_fbx.py')=='0e5215d0a72b39e7f758a9e71d205ef44ce49b759a2022e8f674ebb6a73f151b'
with zipfile.ZipFile(S/'private/Akane_1.1_patch.zip')as z,z.open(z.namelist()[0])as m,tarfile.open(fileobj=m,mode='r|gz')as t:
 paths={};assets={}
 for j in t:
  if not j.isfile():continue
  k,_,ext=j.name.partition('/')
  if ext=='pathname' and j.size<8192:paths[k]=t.extractfile(j).read().decode()
  if ext=='asset' and j.size<20*2**20:
   r=t.extractfile(j).read()
   if r.startswith(b'Kaydara FBX Binary'):assets[k]=r
 raw=next(v for k,v in assets.items()if Path(paths[k]).name=='PC_akane.fbx')
assert hashlib.sha256(raw).hexdigest()==SOURCE
f=FBX(raw);objs={x.props[0]:x for x in f.tree('Objects').kids if x.props and isinstance(x.props[0],int)};inc=collections.defaultdict(list)
for x in f.tree('Connections').kids:
 if x.name=='C' and len(x.props)>=3 and all(isinstance(q,int)for q in x.props[1:3]):inc[x.props[2]].append(x.props[1])
def kids(i,n,s=None):return [objs[j]for j in inc[i]if j in objs and objs[j].name==n and(s is None or text(objs[j].props[2])==s)]
m=next(o for o in objs.values()if o.name=='Model'and text(o.props[1])=='Body');g=kids(m.props[0],'Geometry','Mesh')[0];p=properties(m)
x,y,z=np.radians(p.get('Lcl Rotation',[0,0,0]));cx,cy,cz=np.cos([x,y,z]);sx,sy,sz=np.sin([x,y,z])
R=np.array([[cz,-sz,0],[sz,cz,0],[0,0,1]])@np.array([[cy,0,sy],[0,1,0],[-sy,0,cy]])@np.array([[1,0,0],[0,cx,-sx],[0,sx,cx]])
sc=np.asarray(p.get('Lcl Scaling',[1,1,1]));tr=np.asarray(p.get('Lcl Translation',[0,0,0]))
P=(g.value('Vertices').reshape(-1,3)*sc)@R.T+tr;F=polies(g.value('PolygonVertexIndex'));T=np.asarray([[q[0],q[j],q[j+1]]for q in F for j in range(1,len(q)-1)],int);st=np.r_[0,np.cumsum([len(q)-2 for q in F])]
assert (len(P),len(T))==(4077,6754)
par=np.arange(len(P))
def find(i):
 while i!=par[i]:par[i]=par[par[i]];i=par[i]
 return i
edges=collections.defaultdict(list)
for j,q in enumerate(F):
 for A,B in zip(q,np.roll(q,-1)):edges[tuple(sorted((A,B)))].append(j)
for A,B in edges:
 i,j=find(A),find(B)
 if i!=j:par[j]=i
compid=np.array([find(q[0])for q in F]);cc=[]
for k,_ in collections.Counter(compid.tolist()).most_common():
 fi=np.flatnonzero(compid==k);v=np.unique(np.concatenate([F[i]for i in fi]));ti=np.concatenate([np.arange(st[j],st[j+1])for j in fi]);cc.append((v,ti))
assert len(cc)==63 and [(len(cc[i][0]),len(cc[i][1]))for i in (13,14,17,18)]==[(69,120),(69,120),(53,88),(53,88)]
ti=np.concatenate([cc[i][1]for i in IDS]);owner=np.concatenate([np.full(len(cc[i][1]),i,int)for i in IDS]);v=np.unique(T[ti]);I=np.searchsorted(v,T[ti]);Q=P[v]
assert len(ti)==3884
gl=np.unique(np.concatenate([cc[i][0]for i in (17,18)]));glidx=np.searchsorted(v,gl);assert len(glidx)==106 and np.array_equal(v[glidx],gl)
meta={};known={};held={}
for b in kids(g.props[0],'Deformer','BlendShape'):
 for c in kids(b.props[0],'Deformer','BlendShapeChannel'):
  k=text(c.props[1])
  if k not in KEYS:continue
  s=kids(c.props[0],'Geometry','Shape')[0];ix=s.value('Indexes');w=c.value('FullWeights')
  assert len(np.unique(ix))==len(ix) and bool(np.all(w==100)) and ix.min()>=0 and ix.max()<len(P)
  dp=np.zeros_like(P);dp[ix]=(s.value('Vertices').reshape(-1,3)*sc)@R.T
  assert np.isfinite(dp).all()
  # Actual authoritative source endpoint; projected glint XY is shared oracle.
  # No hidden target Z read by any estimator; this writer puts it in the evaluator-only sidecar.
  target=Q+dp[v]
  h=target[glidx,2].copy()
  src=target.copy();src[glidx,2]=Q[glidx,2]
  known[k]=src;held[k]=h
  meta[k]={'originalSparseCount':int(len(ix)),'nativeIndexSHA':ah(ix),'fullWeightsSHA':ah(w),'sourceKnownArraySHA':ah(src),'heldGlintZSHA':ah(h),'includedIrisVertices':int(len(np.intersect1d(ix,np.concatenate([cc[i][0]for i in (13,14)])))),'includedGlintVertices':int(len(np.intersect1d(ix,gl)))}
assert set(known)==set(KEYS) and all(meta[k]['includedGlintVertices']==106 for k in KEYS)
D.mkdir(parents=True,exist_ok=False)
np.savez_compressed(D/'native-neutral.npz',P=Q,I=I,owner=owner,originalV=v,originalT=ti,glintRows=glidx)
np.savez_compressed(D/'source-known-pose-and-oracle-xy.npz',**{k:known[k] for k in KEYS})
np.savez_compressed(D/'held-native-glint-Z-private.npz',**{k:held[k] for k in KEYS})
receipt={'source':'Akane PC1.1 original creator CC0 1.0; https://booth.pm/ja/items/8861598; original source rights recorded in canonical donor-source-audit.json. No SDK/shader/third-party reference data transferred.', 'sourceArchiveSHA':ARCHIVE,'sourceFBXSHA':SOURCE,'sourceFBXBytes':len(raw),'nativeHeadAllV':len(P),'nativeHeadAllT':len(T),'nativeRosterV':len(Q),'nativeRosterT':len(I),'visibleRoster':list(IDS),'nativeGroupCounts':{str(i):{'V':len(cc[i][0]),'T':len(cc[i][1])}for i in IDS},'nativeUnit':'metres, original FBX object rest transform via independent explicit RzRyRx (math equivalent; no SciPy dependency).','sourceTransform':{'nativeLclRotationDeg':p.get('Lcl Rotation',[0,0,0]),'scaling':sc.tolist(),'translation':tr.tolist()},'nativeFullNeutralSHA':{'P':ah(P),'T':ah(T)},'nativeNeutralExcerptSHA':{k:ah(x)for k,x in [('P',Q),('I',I),('owner',owner),('originalV',v),('originalT',ti),('glintRows',glidx)]},'keys':meta,'sourceFiles':{n:hf(D/n)for n in ('native-neutral.npz','source-known-pose-and-oracle-xy.npz','held-native-glint-Z-private.npz')},'privacy':'Explicit source-private actual CC0 excerpt only. Original FBX/atlas/materials not copied. Isolate held Z until all neutral source qualification and A/B candidate freeze; the acquisition decoder reads actual original fields only to write separate source-known input and sealed held arrays, not to tune or choose targets.'}
(D/'source-receipt.json').write_text(json.dumps(receipt,indent=2,sort_keys=True,allow_nan=False)+'\\n')
print(json.dumps({'sourceFBX':SOURCE,'nativeV':len(Q),'nativeT':len(I),'glintRows':len(glidx),'keys':{k:{'glint':meta[k]['includedGlintVertices'],'iris':meta[k]['includedIrisVertices']}for k in KEYS},'receiptSHA':hf(D/'source-receipt.json'),'bytes':sum(x.stat().st_size for x in D.iterdir())},indent=2))

