"""Private observation capture only. No source-coordinate use inside fit."""
from pathlib import Path
import numpy as np,json,sys
from PIL import Image
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
sys.path.insert(0,str(Path(__file__).parent.parent/'q3-real-v1'))
from raster import private_local,render,TRAIN,camera,SIZE,SC
D=Path(__file__).parent;cut=(SIZE/2-275)/SC
P,F=private_local(D.parent/'private-tail-source.npz');V=[];G=[];cache={}
def add(p):
 k=tuple(np.round(p,10))
 if k not in cache:cache[k]=len(V);V.append(p)
 return cache[k]
for f in F:
 poly=P[f];r=[]
 for a,b in zip(poly,np.roll(poly,-1,axis=0)):
  da,db=cut-a[1],cut-b[1]
  if da>=0:r.append(a)
  if da*db<0:
   q=a+da/(da-db)*(b-a);q[1]=cut;r.append(q)
 if len(r)<3:continue
 for i in range(1,len(r)-1):
  p=np.array([r[0],r[i],r[i+1]])
  if np.linalg.norm(np.cross(p[1]-p[0],p[2]-p[0]))>1e-11:
   ids=list(map(add,p))
   if len(set(ids))==3:G.append(ids)
V=np.array(V);G=np.array(G);e=np.concatenate([G[:,[0,1]],G[:,[1,2]],G[:,[2,0]]])
n,lab=connected_components(coo_matrix((np.ones(len(e)),(e[:,0],e[:,1])),shape=(len(V),len(V))).tocsr(),directed=False)
label=lab[np.argmin(V[:,1])];G=G[lab[G[:,0]]==label];ix=np.unique(G);remap=np.full(len(V),-1);remap[ix]=np.arange(len(ix));V=V[ix];G=remap[G]
np.savez_compressed(D/'private/distal-source.npz',V=V,F=G)
for i,angle in enumerate(TRAIN):
 mask,depth,rgb=render(V,G,*angle);Image.fromarray(mask.astype(np.uint8)*255).save(D/f'train/mask-{i:02}.png');Image.fromarray(rgb).save(D/f'private/actual-train-{i:02}.png')
meta=dict(size=SIZE,scale=SC,angles=TRAIN,cameras=[camera(*a).tolist()for a in TRAIN],rootY=cut,input='actual isolated source tail selected by observed image height, fixed mask cameras')
(D/'train/cameras.json').write_text(json.dumps(meta,indent=1));print('actual source cut components',n,'selected V/T',len(V),len(G))
