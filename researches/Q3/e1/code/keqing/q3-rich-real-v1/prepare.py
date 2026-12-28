from pathlib import Path
import numpy as np,json,sys
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from PIL import Image
D=Path(__file__).parent
sys.path.insert(0,str(D.parent/'q3-real-v1'))
from raster import private_local
P,F=private_local(D.parent/'private-tail-source.npz')
SIZE=384;SC=640.
def cut(row):
 y=(SIZE/2-row)/SC;V=[];G=[];cache={}
 def add(p):
  k=tuple(np.round(p,10))
  if k not in cache:cache[k]=len(V);V.append(p)
  return cache[k]
 for f in F:
  poly=P[f];r=[]
  for a,b in zip(poly,np.roll(poly,-1,axis=0)):
   da,db=y-a[1],y-b[1]
   if da>=0:r.append(a)
   if da*db<0:
    q=a+da/(da-db)*(b-a);q[1]=y;r.append(q)
  if len(r)<3:continue
  for i in range(1,len(r)-1):
   p=np.array([r[0],r[i],r[i+1]])
   if np.linalg.norm(np.cross(p[1]-p[0],p[2]-p[0]))>1e-11:
    ids=list(map(add,p))
    if len(set(ids))==3:G.append(ids)
 V=np.array(V);G=np.array(G);e=np.concatenate([G[:,[0,1]],G[:,[1,2]],G[:,[2,0]]]);n,lab=connected_components(coo_matrix((np.ones(len(e)),(e[:,0],e[:,1])),shape=(len(V),len(V))).tocsr(),directed=False)
 out=[]
 for label in range(n):
  g=G[lab[G[:,0]]==label];ix=np.unique(g);remap=np.full(len(V),-1);remap[ix]=np.arange(len(ix));v=V[ix];g=remap[g]
  if len(v)<3:continue
  out.append((v,g))
 return sorted(out,key=lambda a:(a[0][:,1].min(),-len(a[1])))

parts=cut(225);V,F=parts[2];V[:,1]+=.09
assert len(V)==33 and len(F)==53
np.savez_compressed(D/'private/source.npz',V=V,F=F)
from photometry import SIZE,SC,TRAIN,camera,LIGHT,AMB,DIFF,render,intensity
for i,ang in enumerate(TRAIN):
 m,depth,n=render(V,F,camera(*ang))
 Image.fromarray(m.astype(np.uint8)*255).save(D/f'train/mask-{i:02}.png')
 for j,L in enumerate(LIGHT):
  Image.fromarray(intensity(m,n,L)).save(D/f'train/light-{i:02}-{j:02}.png')
meta=dict(size=SIZE,scale=SC,rootY=(192-225)/640+.09,angles=TRAIN,cameras=[camera(*a).tolist()for a in TRAIN],lights=LIGHT.tolist(),ambient=AMB,diffuse=DIFF,input='actual isolated third-longest distinct cut source; linear 8-bit known-light images, no normal/depth/geometry stored in train')
(D/'train/cameras.json').write_text(json.dumps(meta,indent=1));print('real selected source',len(V),len(F),'parts at cut',len(parts))
