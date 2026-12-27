from pathlib import Path
import sys,json
import numpy as np
from PIL import Image
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
D=Path(__file__).parent
sys.path.insert(0,str(D.parent/'q3-real-v1'))
from raster import private_local
sys.path.insert(0,str(D))
from photometry import SIZE,SC,TRAIN,HELD,camera,render,color
P,F=private_local(D.parent/'private-tail-source.npz')
def clip(P,F):
 v=[];g=[];cache={};cut=-.08
 def add(q):
  k=tuple(np.round(q,10))
  if k not in cache:cache[k]=len(v);v.append(q)
  return cache[k]
 for face in F:
  poly=P[face];r=[]
  for a,b in zip(poly,np.roll(poly,-1,axis=0)):
   da,db=cut-a[1],cut-b[1]
   if da>=0:r.append(a)
   if da*db<0:
    q=a+da/(da-db)*(b-a);q[1]=cut;r.append(q)
  for j in range(1,len(r)-1):
   q=np.array([r[0],r[j],r[j+1]])
   if np.linalg.norm(np.cross(q[1]-q[0],q[2]-q[0]))>1e-11:
    idx=list(map(add,q))
    if len(set(idx))==3:g.append(idx)
 v=np.asarray(v);v[:,1]+=.16;g=np.asarray(g,np.int32)
 e=np.concatenate([g[:,[0,1]],g[:,[1,2]],g[:,[2,0]]]);a=csr_matrix((np.ones(len(e)),(e[:,0],e[:,1])),shape=(len(v),len(v)))
 n,ids=connected_components(a,directed=False);assert n==4
 return v,g,ids
PALETTE=np.array([[225,63,64],[65,195,83],[65,122,229],[229,180,55],[242,240,238]],np.uint8)
def visible(v,f,ids,ang):
 cam=camera(*ang);m,z,n=render(v,f,cam)
 ms=[];zs=[]
 for k in range(4):
  a,b,_=render(v,f[ids[f[:,0]]==k],cam);ms.append(a);zs.append(b)
 ms=np.array(ms);zs=np.array(zs);assert np.array_equal(ms.any(0),m) and np.array_equal(zs.max(0),z)
 vi=zs.argmax(0);vi[~m]=4
 return m,vi,ms,color(m,n,[-.45,.65,.85])
if __name__=='__main__':
 v,g,ids=clip(P,F);assert (len(v),len(g))==(135,219)
 for i,ang in enumerate(TRAIN):
  m,vi,_,rgb=visible(v,g,ids,ang)
  Image.fromarray(m.astype(np.uint8)*255).save(D/f'train/mask-{i:02}.png')
  Image.fromarray(rgb).save(D/f'train/rgb-{i:02}.png')
  Image.fromarray(PALETTE[vi]).save(D/f'train/id-{i:02}.png')
 (D/'train/cameras.json').write_text(json.dumps({'size':SIZE,'scale':SC,'angles':TRAIN,'cameras':[camera(*a).tolist()for a in TRAIN],'rootY':.08,'queryRows':[46,54,62,72,84,104,130,160,200,260,320],'paletteRGB':PALETTE.tolist(),'scope':'actual visible z-buffer component IDs ground-truth assistance, no hidden/amodal masks, neutral source RGB/mask only'},indent=1))
