"""Actual original source PC Hair_front known host shape input, neutral original independent hairpin. Target pin shape values not accessed."""
from pathlib import Path
import sys,zipfile,hashlib,json,collections,numpy as np
import os
R=Path(os.environ['ANIMAKE_Q9E62_REPO']);S=Path(os.environ['ANIMAKE_Q9E62_SRC']);sys.path[:0]=[os.environ['ANIMAKE_Q9E62_DEPS'],str(R)]
from donor_probe import FBX,text,mesh_data,components
D=Path(__file__).resolve().parent;Z=S/'private/akane_ver1.0.zip';sha=lambda x:hashlib.sha256(x).hexdigest()
KEYS=('hair_front_R_short','hair_front_R_big')
def closest(p,vertices,faces):
 a=vertices[faces[:,0]];b=vertices[faces[:,1]];c=vertices[faces[:,2]];u=b-a;v=c-a;w=p-a;uu=np.einsum('ij,ij->i',u,u);vv=np.einsum('ij,ij->i',v,v);uv=np.einsum('ij,ij->i',u,v);uw=np.einsum('ij,ij->i',u,w);vw=np.einsum('ij,ij->i',v,w);det=uu*vv-uv*uv
 s=np.divide(uw*vv-vw*uv,det,out=np.zeros(len(a)),where=det>1e-30);t=np.divide(vw*uu-uw*uv,det,out=np.zeros(len(a)),where=det>1e-30);bw=np.c_[1-s-t,s,t];pp=np.einsum('ni,nij->nj',bw,vertices[faces]);dist=np.linalg.norm(pp-p,axis=1);dist[(bw<0).any(1)|(det<=1e-30)]=np.inf
 best=(dist.min(),int(dist.argmin()),bw[dist.argmin()].copy())
 for j,k in ((0,1),(1,2),(2,0)):
  aa=vertices[faces[:,j]];bb=vertices[faces[:,k]];d=bb-aa;norm=np.einsum('ij,ij->i',d,d);ts=np.clip(np.divide(np.einsum('ij,ij->i',p-aa,d),norm,out=np.zeros(len(d)),where=norm>0),0,1);p2=aa+ts[:,None]*d;dis=np.linalg.norm(p2-p,axis=1);ix=int(dis.argmin())
  if dis[ix]<best[0]-1e-15:
   ww=np.zeros(3);ww[j]=1-ts[ix];ww[k]=ts[ix];best=(float(dis[ix]),ix,ww)
 return best
with zipfile.ZipFile(Z)as z:raw=z.read(next(n for n in z.namelist()if n.endswith('/PC_akane.fbx')))
g=mesh_data(raw);pin=g['C_hairpin'];host=g['Hair_front'];P=pin['P'];H=host['P'];I=host['T']
assert sha(raw)=='664dddfd2eb1d262cf4925de4c657b789975b236842d73c8b9cc22cf0b9f89f7'
f=FBX(raw);objs={int(x.props[0]):x for x in f.tree('Objects').kids if x.props and isinstance(x.props[0],int)};ch=collections.defaultdict(list)
for c in f.tree('Connections').kids:
 if c.name=='C'and len(c.props)>=3 and isinstance(c.props[1],int)and isinstance(c.props[2],int):ch[c.props[2]].append(c.props[1])
meta={}
for k,x in objs.items():
 if x.name!='Model'or text(x.props[1])not in ('C_hairpin','Hair_front'):continue
 name=text(x.props[1]);ge=next(objs[i]for i in ch[k]if objs[i].name=='Geometry'and text(objs[i].props[2])=='Mesh');rows={}
 for j in ch[ge.props[0]]:
  if objs[j].name!='Deformer'or text(objs[j].props[2])!='BlendShape':continue
  for i in ch[j]:
   if objs[i].name!='Deformer'or text(objs[i].props[1])not in KEYS:continue
   s=next(objs[a]for a in ch[i]if objs[a].name=='Geometry');ix=s.value('Indexes');assert ix is not None
   rows[text(objs[i].props[1])]={'nativeAuthorSparseRowCount':len(ix),'sourceIndicesSHA':sha(np.asarray(ix,dtype='<i8').tobytes()),'sourceFullWeights':np.asarray(objs[i].value('FullWeights')).tolist()}
 meta[name]=rows
cc=components(P,pin['F']);wcc=components(P,pin['F'],weld=True);q=[];anchor={}
for ii,c in enumerate(cc):
 ids=np.asarray(c['rawVIndices']);z=[closest(P[i],H,I)for i in ids];dist=np.array([a[0]for a in z]);tri=np.array([a[1]for a in z]);bc=np.stack([a[2]for a in z]);X=np.einsum('ni,nij->nj',bc,H[I[tri]]);sv=np.linalg.svd(X-X.mean(0),compute_uv=False);native={}
 for key in KEYS:
  dh=host['shapes'][key] # known native host input, not pin target.
  Y=np.einsum('ni,nij->nj',bc,(H+dh)[I[tri]]);e=np.linalg.norm(Y-X,axis=1)*1000;native[key]={'actualKnownHostAnchorMotionMMMinMedianMax':[float(e.min()),float(np.median(e)),float(e.max())],'actualKnownHostMovedAnchorCountGT1mm':int((e>1).sum()),'knownHostEndpointAnchorSingularValuesMM':(np.linalg.svd(Y-Y.mean(0),compute_uv=False)*1000).tolist(),'actualKnownHostShapeDeltaSHA':sha(np.ascontiguousarray(dh).tobytes())}
 q.append({'component':ii,'nativeAccessoryV':len(ids),'nativeAccessoryT':int(c['tri']),'neutralClosestHostDistMMMinMedianMax':[float(dist.min()*1000),float(np.median(dist)*1000),float(dist.max()*1000)],'neutralHostAnchorSingularValuesMM':(sv*1000).tolist(),'nativeUniqueClosestTriangles':len(set(tri.tolist())),'actualHostInputEndpoints':native})
 anchor[str(ii)]={'pinVertexRows':ids.tolist(),'hostTriangleIDs':tri.tolist(),'nativeNeutralBarycentric':bc.tolist()}
out={'actualOriginalPCFBXSHA':sha(raw),'actualOriginalArchiveSHA':sha(Z.read_bytes()),'actualNativeNeutralHairpinVAndT':[len(P),len(pin['T'])],'actualNativeHostVAndT':[len(H),len(I)],'actualNativePinComponentsRawAndWeld':[len(cc),len(wcc)],'actualSourceShapeMetadataNoPinDeltaRead':meta,'actualKnownNeutralAttachmentSupport':q,'nativeNeutralHairpinSHA':sha(P.tobytes()),'nativeHostNeutralSHA':sha(H.tobytes()),'actualNeutralAnchorRecipeSHA':sha(json.dumps(anchor,sort_keys=True).encode()),'scope':'Actual original source neutral C_hairpin and known actual Hair_front host native authored endpoints only, original target pin selected shapes numeric positions never accessed. Source nearest actual triangle/barycentric support, no candidate constructed.'}
(D/'source-qualification.json').write_text(json.dumps(out,indent=2)+'\n');(D/'neutral-anchor-recipe-private.json').write_text(json.dumps(anchor,indent=2)+'\n')
print('SHA',sha((D/'source-qualification.json').read_bytes()));print(json.dumps(q,indent=2))
