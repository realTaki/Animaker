"""Exact original native artist F revisions. Target neutral and key metadata accessor only, no target shape Vertex values."""
from pathlib import Path
import sys,hashlib,json,collections,numpy as np
from scipy.spatial.transform import Rotation
S=Path('${ANIMAKE_AUTHORIZED_SIROINO_SOURCE_ROOT}');R=Path('${ANIMAKE_HISTORICAL_REPO_ROOT}');sys.path[:0]=[str(S),str(R/'researches/Q9/e6'),str(R)]
from donor_probe import FBX,text,properties,polies,components,raw_zip,patch_assets,mesh_data
from scipy.spatial import cKDTree
D=Path(__file__).resolve().parent;KEYS=('Knee_Slim','hair_ahoge_long','hair_ahoge_short','hair_ahoge_big')
sha=lambda b:hashlib.sha256(b).hexdigest()
def hf(p):return sha(Path(p).read_bytes())
def ah(a):return sha(np.ascontiguousarray(a).tobytes())
def wr(p,x):Path(p).write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def known_source():
 A=raw_zip('akane_ver1.0.zip','F_akane.fbx');B=patch_assets()[0]['F_akane.fbx'];tex=raw_zip('akane_ver1.0.zip','EX3_Q.png')
 assert sha(A)=='fd8f84d4a60162ea809332a4798eef13f00d5e7bcba65ae68e299b4d3cd90c26'and sha(B)=='d92a6d8d03b663bfc09d9867fb8afb6913b3b148b7da63a50b508098e728dbb5'and sha(tex)=='1d9299fda1a2922ce3d6eb77f6d4113cfc4fbe53716dd2e7abef04c91f40594c'
 return A,B,tex
def neutral(raw):
 f=FBX(raw);objs={x.props[0]:x for x in f.tree('Objects').kids if x.props and isinstance(x.props[0],int)};inc=collections.defaultdict(list)
 for n in f.tree('Connections').kids:
  if n.name=='C'and len(n.props)>=3 and all(isinstance(x,int)for x in n.props[1:3]):inc[n.props[2]].append(n.props[1])
 def kids(i,k,s=None):return [objs[j]for j in inc[i]if j in objs and objs[j].name==k and(s is None or text(objs[j].props[2])==s)]
 m=next(x for x in objs.values()if x.name=='Model'and text(x.props[1])=='Body');g=kids(m.props[0],'Geometry','Mesh')[0];p=properties(m)
 assert not any(k in p for k in ('GeometricTranslation','GeometricRotation','GeometricScaling','PreRotation','PostRotation'))
 rot=Rotation.from_euler('xyz',p.get('Lcl Rotation',[0,0,0]),degrees=True);sc=np.array(p.get('Lcl Scaling',[1,1,1]));P=rot.apply(g.value('Vertices').reshape(-1,3)*sc)+np.array(p.get('Lcl Translation',[0,0,0]));F=polies(g.value('PolygonVertexIndex'));T=np.array([[q[0],q[j],q[j+1]]for q in F for j in range(1,len(q)-1)])
 U=g.first('LayerElementUV');UV=U.value('UV').reshape(-1,2);UI=U.value('UVIndex');C=np.r_[0,np.cumsum([len(q)for q in F])[:-1]];UV=UV[UI if UI is not None else np.arange(sum(map(len,F)))]
 U=np.array([[UV[o],UV[o+j],UV[o+j+1]]for q,o in zip(F,C)for j in range(1,len(q)-1)])
 nl=g.first('LayerElementNormal');N=nl.value('Normals').reshape(-1,3);NI=nl.value('NormalsIndex');NI=NI if NI is not None else np.arange(sum(map(len,F)));assert text(nl.value('MappingInformationType'))=='ByPolygonVertex'and len(NI)==sum(map(len,F));N=rot.apply(N[NI]/sc);N=np.array([[N[o],N[o+j],N[o+j+1]]for q,o in zip(F,C)for j in range(1,len(q)-1)])
 inputs={};keys=[];skin=[]
 for s in kids(g.props[0],'Deformer','Skin'):
  for c in kids(s.props[0],'Deformer','Cluster'):
   ix=c.value('Indexes');w=c.value('Weights');b=kids(c.props[0],'Model')[0];trans=c.value('Transform');bind=c.value('TransformLink')
   if ix is not None and w is not None:skin.append((text(c.props[1]),ix,w,ah(trans),ah(bind),text(b.props[1])))
 for b in kids(g.props[0],'Deformer','BlendShape'):
  for c in kids(b.props[0],'Deformer','BlendShapeChannel'):
   k=text(c.props[1]);keys.append(k)
   if k not in KEYS:continue
   s=kids(c.props[0],'Geometry','Shape');assert len(s)==1
   ix=s[0].value('Indexes');weights=np.asarray(c.value('FullWeights'));assert ix is not None and len(ix)==len(np.unique(ix))and ix.min()>=0 and ix.max()<len(P) and np.all(weights==100)
   inputs[k]={'sourceSparseRows':len(ix),'sourceSparseIDSHA':ah(ix),'fullWeight100':True}
 textures=[text(v.value('Media'))for v in objs.values()if v.name=='Texture'];assert textures==['EX3_Q.png']
 assert set(inputs)==set(KEYS)and len(keys)==401
 return {'P':P,'F':F,'T':T,'UV':U,'N':N,'skin':skin,'keys':keys,'knownMetadata':inputs,'textureSource':textures}
def attrs(g):return {k:ah(g[k])for k in ('P','T','UV','N')}|{'skin':[{'cluster':n,'I':ah(i),'W':ah(w),'nativeTransformSHA':s,'nativeBindSHA':t,'sourceBone':b}for n,i,w,s,t,b in g['skin']],'nativeKeysSHA':sha(json.dumps(g['keys']).encode())}
def groups(g,old):
 P=g['P'];di,i=cKDTree(old).query(P);U=di>1e-6;adj=collections.defaultdict(set)
 for f in g['F']:
  for x,y in zip(f,np.roll(f,1)):adj[int(x)].add(int(y));adj[int(y)].add(int(x))
 left=set(np.flatnonzero(U).tolist());out=[];support=np.zeros(len(P),bool)
 while left:
  u=min(left);left.remove(u);vs={u};todo=[u]
  while todo:
   k=todo.pop()
   for t in adj[k]&left:left.remove(t);vs.add(t);todo.append(t)
  bs=sorted(set.union(*(adj[k]for k in vs))-vs);us=sorted(vs);J=np.zeros((len(us),len(us)));B=np.zeros((len(us),len(bs)));mn=np.inf
  for ix,k in enumerate(us):
   for z in sorted(adj[k]):
    a=float(np.linalg.norm(P[k]-P[z]));assert a>1e-9
    mn=min(mn,a);w=1/a;J[ix,ix]+=w
    if z in vs:J[ix,us.index(z)]-=w
    else:B[ix,bs.index(z)]+=w
  c=float(np.linalg.cond(J))if bs else None
  if bs:assert c<1e8 and not U[bs].any();support[us]=True
  out.append({'u':np.array(us),'b':np.array(bs,dtype=int),'J':J,'B':B,'condition':c,'minEdgeM':mn})
 return U,i,di,support,out
def scope_geometry(g,old,Q,groups_):
 # Original target component containing each source-known supported unknown group that has old boundary dP>0.05mm.
 C=components(g['P'],g['F']);src=old['shapes'];owner=np.full(len(g['P']),-1,int)
 for j,c in enumerate(C):owner[c['rawVIndices']]=j
 assert all((owner[r["u"]]>=0).all() and (owner[r["b"]]>=0).all() for r in groups_)
 out={}
 for key in KEYS:
  d=src[key];ids=[];related=[]
  for n,r in enumerate(groups_):
   if len(r['b'])and np.linalg.norm(d[Q[r['b']]],axis=1).max()>.00005:
    ids.append(n);related+=np.unique(owner[r['u']]).tolist()
  allr=np.unique(np.concatenate([groups_[n]['u']for n in ids]));vs=np.unique(np.concatenate([C[n]['rawVIndices']for n in sorted(set(related))]));ok=(np.isin(vs,allr,invert=True))
  # Include only retained exact rows for target native preknown proposed motion; unknown target geometry itself neutral only.
  known=np.isin(vs,np.concatenate([r['u']for r in groups_]),invert=True);P=g['P'][vs];M=P[known]+d[Q[vs[known]]];Z=np.vstack((P,M));lo=Z.min(0);hi=Z.max(0);out[key]={'activeSupportedGroups':ids,'activeSupportedUnknownRows':allr.tolist(),'nativeNeutralComponentIDs':sorted(set(related)),'nativeLocalCenter':((lo+hi)/2).tolist(),'nativeLocalSpan':float(max(.12,1.35*np.ptp(Z,axis=0).max()))}
 return out
if __name__=='__main__':
 A,B,t=known_source();a=mesh_data(A)['Body'];g=neutral(B);U,i,di,s,gs=groups(g,a['P']);assert len(g['P'])==5742 and len(g['T'])==9855 and U.sum()==76 and s.sum()==39 and len(a['P'])==6208
 scope=scope_geometry(g,a,i,gs);q={'sourceActualSelectedTargetMetadataOnly':g['knownMetadata'],'sourceOriginalTargetNeutralAttributes':attrs(g),'sourceActualOriginalTargetTextureSHA':sha(t),'sourceActualOriginalTargetFBXSHA':sha(B),'actualGroupConditioning':[{'unknownRows':len(r['u']),'boundaryRows':len(r['b']),'condition':r['condition'],'minActualNativeOriginalEdgeMM':r['minEdgeM']*1000}for r in gs],'actualSelectedKeyKnownSourceSupportAndCameraScope':scope,'actualKnownOriginalSourceShapesSHA':{k:ah(a['shapes'][k])for k in KEYS},'scope':'Read target neutral P/F/T/UV/N/W/rig hashes and selected target sparse index/full weight metadata only; target selected Shape Vertices never requested. Actual old author source shape values determine preknown supported groups and local camera gauge. No candidate or actual render.'}
 wr(D/'source-neutral-attributes.json',q);print(hf(D/'source-neutral-attributes.json'));print(json.dumps({'actualCondition':q['actualGroupConditioning'],'sourceOnlyScopes':scope},indent=2))
