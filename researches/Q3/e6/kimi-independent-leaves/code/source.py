"""Private native source observer. Only actual source raster observations (not target depth/positions) become fit input."""
from pathlib import Path
import os
import sys,json,hashlib,io
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from PIL import Image
R=Path(os.environ['ANIMAKE_REPO']).resolve();sys.path.insert(0,str(R/'base/qa'));from posed_glb import PosedGLB;from render_views import Camera,raster,clay
D=Path(__file__).resolve().parent;SOURCE=Path(os.environ['ANIMAKE_KIMI_VRM']).resolve();sha=lambda k:hashlib.sha256(Path(k).read_bytes()).hexdigest()
IDS=[76,78]
def components(P,F):
 u=np.unique(F);v,iv=np.unique(P[u],axis=0,return_inverse=True);f=iv[np.searchsorted(u,F)];E=np.vstack([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]]);nc,l=connected_components(coo_matrix((np.ones(len(E)),tuple(E.T)),shape=(len(v),len(v))).tocsr(),directed=False);sz=np.bincount(l[f[:,0]]);o=sorted(range(nc),key=lambda i:(-sz[i],float(v[l==i,0].mean())));ll=np.zeros(nc,int);ll[o]=np.arange(1,nc+1);return ll[l[f[:,0]]]
def weld(P,F):
 u=np.unique(F);v,iv=np.unique(P[u],axis=0,return_inverse=True);return v,iv[np.searchsorted(u,F)]
def load():
 assert sha(SOURCE)=='27893f3d507d2bf41296ec36dff0401b69ce6458df63398bd6f84caa475f82cb';m=PosedGLB(SOURCE);parts={a.name:a for a in m.parts()};d=m.doc;data={};raw={};ctx={};target={}
 for n,j,nm,r in m.surfaces():
  k=r['material'];a=d['materials'][k];P=parts[nm].points;F=parts[nm].triangles;tex=a.get('pbrMetallicRoughness',{}).get('baseColorTexture');U=np.zeros((len(P),2));A=np.ones((2,2))
  if tex:
   tf=tex.get('extensions',{}).get('KHR_texture_transform',{});assert tf.get('offset',[0,0])==[0,0] and tf.get('scale',[1,1])==[1,1]
   U=m.array(r['attributes']['TEXCOORD_0']);sr=d['textures'][tex['index']]['source'];bi=d['images'][sr]['bufferView'];bv=d['bufferViews'][bi];o=bv.get('byteOffset',0);im=Image.open(io.BytesIO(bytes(m.file.bin[o:o+bv['byteLength']]))).convert('RGBA');A=np.asarray(im)[:,:,3]/255
  A*=a.get('pbrMetallicRoughness',{}).get('baseColorFactor',[1,1,1,1])[3];mode=a.get('alphaMode','OPAQUE')
  if mode=='OPAQUE':A=np.ones_like(A)
  if k in [10,17]:
   lab=components(m.array(r['attributes']['POSITION']),F)
   for i in np.unique(lab):
    G=F[lab==i];v,f=weld(P,G)
    if k==17 and i in IDS:target[int(i)]=(P,G,U,A,mode);raw[int(i)]=(v,f)
    else:ctx[f'h{k}:{i}']=(v,f)
   F=F[~np.isin(lab,IDS)] if k==17 else F
  else:ctx[f'm{k}']=weld(P,F)
  data[k]=(P,F,U,A,mode)
 assert set(target)==set(IDS);assert [len(raw[i][1])for i in IDS]==[132,124]
 return data,target,raw,ctx
def render(c,part,one_sided=False):
 P,F,U,A,mode=part;h,b,near=raster(c(P),F,c.size,one_sided);H,W=A.shape;hit=h>=0;y,x=np.where(hit);co=np.einsum('nij,ni->nj',U[F[h[y,x]]],b[y,x]);px=np.clip(co[:,0]*W-.5,0,W-1);py=np.clip(co[:,1]*H-.5,0,H-1);x0=px.astype(int);x1=np.minimum(x0+1,W-1);y0=py.astype(int);y1=np.minimum(y0+1,H-1);a=np.stack([A[y0,x0],A[y0,x1],A[y1,x0],A[y1,x1]],1);lo=np.zeros_like(near);hi=np.zeros_like(near);lo[y,x]=a.min(1);hi[y,x]=a.max(1);return h,b,near,lo,hi
def observe(data,target,c):
 # Native alpha-safe physical depth qualification, not full MToon renderer. Unknown nearest material fragments excluded when not definitely opaque.
 S=c.size;known_depth=np.full(S,-np.inf);unknown_depth=np.full(S,-np.inf);nohair=np.full(S,-np.inf);u_nohair=np.full(S,-np.inf)
 for k,part in data.items():
  if k==5:continue
  hit,_,dep,lo,hi=render(c,part);opaque=(hit>=0)&(lo>=.95)
  # Transparent blended faces are not depth writing. For physical opaque support retain only near-opaque pixels; nonzero partial alpha remains unknown.
  uncertain=(hit>=0)&~opaque&(hi>.05)
  # Actual MASK can discard pure transparent fragments; deeper same primitive may be occluded by nearest discarded fragment; conservative unknown when source fragment in front of available support.
  if part[-1]=='MASK':uncertain|=(hit>=0)&~opaque
  known_depth=np.maximum(known_depth,np.where(opaque,dep,-np.inf));unknown_depth=np.maximum(unknown_depth,np.where(uncertain,dep,-np.inf))
  if k not in (10,17):
   nohair=np.maximum(nohair,np.where(opaque,dep,-np.inf));u_nohair=np.maximum(u_nohair,np.where(uncertain,dep,-np.inf))
 # Actual physical brow pigment, positive-side carrier only.
 bp=data[5];h,w,bd,bl,bh=render(c,bp);pigment=(h>=0)&(bl>=.95);yy,xx=np.where(pigment)
 pos=np.einsum('nij,ni->nj',bp[0][bp[1][h[yy,xx]]],w[yy,xx]);side=np.zeros_like(pigment);side[yy,xx]=pos[:,0]>c.target[0]
 available=side&pigment&(bd>nohair+1e-5)&~(u_nohair>bd+1e-5)
 potential=available&(bd>known_depth+1e-5)&~(unknown_depth>bd+1e-5)
 # actual target source views; unknown alpha regions stay outside source fit.
 ds=[];isom=[]
 for i in IDS:
  h,_,dep,lo,hi=render(c,target[i]);mask=(h>=0)&(lo>=.95);assert np.array_equal(mask,h>=0);ds.append(np.where(mask,dep,-np.inf));isom.append(mask)
 near=np.maximum.reduce(ds);which=np.argmax(ds,axis=0)
 # Include the actual largely opaque eyebrow ink as a foreground layer for target owner visibility, when physically in front of carrier.
 depth=np.maximum(known_depth,np.where(available,bd,-np.inf))
 uncertain_owner=(unknown_depth>depth+1e-5)
 known=~uncertain_owner
 source_owner=np.where((near>depth+1e-5)&known,np.asarray(IDS)[which],0).astype('u1')
 source_brow=potential&~(near>bd+1e-5)
 return {'fixed_depth':depth,'fixed_without_brow_depth':known_depth,'known_owner':known,'brow_depth':bd,'potential_brow':potential,'available_brow':available,'source_visible_brow':source_brow,'source_owner':source_owner,**{f'isolated{i}':v for i,v in zip(IDS,isom)}}
