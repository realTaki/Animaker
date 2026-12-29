"""Source-only illustration of where actual evaluated native panel lies on original garment.
This does not score a new fit or depict a full-garment reconstructed candidate.
"""
from pathlib import Path
import hashlib,os,sys,json
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from scipy.spatial import cKDTree
H=Path(__file__).resolve().parent;S=Path(os.environ.get('ANIMAKE_DONOR_HELPERS',H.parent/'animake-siroinosotai62'));E=Path(os.environ.get('ANIMAKE_RENDER_HELPERS',H.parent/'animake-q3e11-visible-parts-62'/'frozen'));sys.path[:0]=[str(S),str(E)]
from donor_probe import patch_assets,mesh_data
from render_views import Camera,raster,clay
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def union(n,pairs):
 u=np.arange(n)
 def find(a):
  while a!=u[a]:u[a]=u[u[a]];a=u[a]
  return a
 for a,b in pairs:
  a,b=find(a),find(b)
  if a!=b:u[b]=a
 return np.array([find(i)for i in range(n)])
z=np.load(H/'private/actual-native-grid.npz',allow_pickle=False);source=json.loads((H/'private/source-map.json').read_text());assert sha(H/'private/actual-native-grid.npz')==source['actual_grid_sha256']
raw=patch_assets()[0]['PC_akane.fbx'];assert hashlib.sha256(raw).hexdigest()==source['source_FBX_sha256']
m=mesh_data(raw)['C_jacket'];p=m['P'];t=m['T'];w=union(len(p),cKDTree(p).query_pairs(1e-7,output_type='ndarray'));tw=w[t];l=union(len(p),np.concatenate([tw[:,[0,1]],tw[:,[1,2]],tw[:,[2,0]]]))[tw[:,0]];ids=np.flatnonzero(l==l[0]);assert len(ids)==1546
F=t[ids];used=np.unique(F);bb=p[used];center=(bb.min(0)+bb.max(0))/2;span=np.linalg.norm(np.ptp(bb,0))*1.05;labels=np.zeros(len(F),int);labels[np.isin(ids,z['original_triangle_ordinals'])]=1;labels[np.isin(ids,z['omitted_context_triangle_ordinals'])]=2;assert (labels==1).sum()==72 and(labels==2).sum()==24
N=460;im=Image.new('RGB',(3*(N+12)+12,N+108),'#f5f3ee');d=ImageDraw.Draw(im);font='/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf';f0=ImageFont.truetype(font,22);sm=ImageFont.truetype(font,16)
d.text((12,8),'Actual native original jacket | evaluated V-neck flank in context',font=f0,fill='#263d52');d.text((12,40),'Blue: actual 72T reconstruction target. Amber: fixed 24T native neighboring cloth in the independent evaluation.',font=sm,fill='#263d52')
for j,(yaw,pit)in enumerate([(0,0),(-45,20),(45,20)]):
 cam=Camera(center,span,yaw,pit,(N,N));hit,_,_=raster(cam(p),F,cam.size,one_sided=False);a=clay(p,F,hit,cam);m0=hit>=0;a[~m0]=255
 for k,col in ((1,np.array([48,146,196])),(2,np.array([218,148,48]))):
  m=m0&(labels[np.maximum(hit,0)]==k);s=a[m].mean(1)/220.;a[m]=np.clip(col[None,:]*s[:,None],0,255).astype(np.uint8)
 x=12+j*(N+12);d.text((x,66),f'{yaw:+g}° yaw / {pit:+g}° pitch',font=sm,fill='#263d52');im.paste(Image.fromarray(a),(x,86))
im.save(H/'actual-eval'/'actual-native-garment-context.jpg',quality=94,optimize=True)
