"""Mask-only solver. No source vertices, held masks, or reference RGB loaded."""
import numpy as np,json,itertools,sys,time
from scipy.ndimage import distance_transform_edt,map_coordinates
from PIL import Image
from pathlib import Path
from raster import row_envelope
H=.0035
AX=[np.arange(a,b+H/2,H)for a,b in [(-.14,.14),(-.28,.28),(-.18,.18)]]
TETS=[[0,1,3,7],[0,3,2,7],[0,2,6,7],[0,6,4,7],[0,4,5,7],[0,5,1,7]]
CUBE=np.array([[i,j,k]for k in [0,1]for j in [0,1]for i in [0,1]],int)
def iso(field,axes):
 shape=np.array(field.shape);flat=field.ravel();V=[];F=[];cache={}
 offset=np.array([a[0]for a in axes]);step=np.array([a[1]-a[0]for a in axes])
 def position(idx):return offset+np.array(np.unravel_index(idx,tuple(shape)))*step
 def crossing(a,b):
  a,b=sorted([int(a),int(b)]);key=(a,b)
  if key not in cache:
   t=flat[a]/(flat[a]-flat[b]);cache[key]=len(V);V.append((1-t)*position(a)+t*position(b))
  return cache[key]
 # fixed cube decomposition shared triangle diagonal on all adjacent faces
 corners=[field[i:shape[0]-1+i,j:shape[1]-1+j,k:shape[2]-1+k]>0 for i,j,k in CUBE]
 cells=np.argwhere(np.logical_or.reduce(corners)&~np.logical_and.reduce(corners))
 for cell in cells:
  ids=np.ravel_multi_index((cell[None,:]+CUBE).T,tuple(shape))
  for tet in TETS:
   c=ids[tet];i=c[flat[c]>0];o=c[flat[c]<0]
   if not len(i)or not len(o):continue
   n=np.mean([position(j)for j in o],0)-np.mean([position(j)for j in i],0)
   if len(i)==1:tris=[[crossing(i[0],j)for j in o]]
   elif len(o)==1:tris=[[crossing(j,o[0])for j in i]]
   else:
    a,b,c,d=[crossing(i0,o0)for i0 in i for o0 in o];tris=[[a,b,d],[a,d,c]]
   for t in tris:
    p,q,r=[V[j]for j in t]
    if np.dot(np.cross(q-p,r-p),n)<0:t=[t[0],t[2],t[1]]
    F.append(t)
 return np.asarray(V),np.asarray(F,dtype=np.int32)
def run(train,out):
 train,out=Path(train),Path(out);meta=json.loads((train/'cameras.json').read_text());assert len(meta['angles'])==6
 # Only mask and camera read here. Do not load anchor RGB or source/held geometry.
 masks=[np.asarray(Image.open(train/f'mask-{i:02}.png'))==255 for i in range(6)]
 xyz=np.stack(np.meshgrid(*AX,indexing='ij'),-1);shape=xyz.shape[:-1];pts=xyz.reshape(-1,3)
 assert all(m.shape==(meta['size'],meta['size'])for m in masks)
 for name in ['A','B']:
  start=time.perf_counter();cpu=time.process_time();field=np.full(len(pts),10000.,np.float32)
  for m,cam in zip(masks,meta['cameras']):
   if name=='A':m=row_envelope(m)
   d=(distance_transform_edt(m)-distance_transform_edt(~m)).astype(np.float32)
   q=pts@np.asarray(cam)[:2].T;uv=q*[meta['scale'],-meta['scale']]+meta['size']/2-.5
   vals=map_coordinates(d,uv[:,::-1].T,order=1,mode='constant',cval=-1000,prefilter=False)+.5
   field=np.minimum(field,vals)
  field=field.reshape(shape);boundary=np.zeros(shape,bool)
  for axis in range(3):
   sl=[slice(None)]*3
   for i in [0,-1]:sl[axis]=i;boundary[tuple(sl)]=True
  touch=int(np.count_nonzero(field[boundary]>0));field[boundary]=np.minimum(field[boundary],-1)
  field[np.abs(field)<1e-10]=1e-10
  V,F=iso(field,AX);np.savez_compressed(out/f'{name}-raw.npz',V=V,F=F)
  (out/f'{name}-raw.json').write_text(json.dumps(dict(V=len(V),T=len(F),boundaryPositive=touch,wallSeconds=time.perf_counter()-start,cpuSeconds=time.process_time()-cpu),indent=1))
  print(name,len(V),len(F),touch,flush=True)
if __name__=='__main__':run(*sys.argv[1:3])
