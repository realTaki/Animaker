from pathlib import Path
import sys,io,json,hashlib,numpy as np
from PIL import Image
from scipy.spatial import cKDTree
R=Path('/home/ubuntu/animaker-migration62/consolidated-role-worktree')
sys.path.insert(0,str(R/'researches/Q4/e5/code'))
from glb_io import read,head,acc,cat_index
P=R/'dist/pilot/anime-pilot.glb';C=R/'tasks/pilot/profile/pilot-neutral-quads.json'
a,b=read(P);node,pr,attrs,F,M=head(a,b);cl=json.loads(C.read_text());fi,loops=cat_index(cl)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
print('source sha',sha(P),'cage',sha(C),'topology exact',np.array_equal(fi,F),'rings exact',loops==pr['extras']['realMeshEdgeLoops'])
mat=a['materials'][pr['material']];print('material',mat)
T=attrs['POSITION'][F].astype(float);A=np.linalg.norm(np.cross(T[:,1]-T[:,0],T[:,2]-T[:,0]),axis=1)/2
for key in ('TEXCOORD_0','TEXCOORD_1'):
 uv=attrs[key][F].astype(float)
 signed=(uv[:,1,0]-uv[:,0,0])*(uv[:,2,1]-uv[:,0,1])-(uv[:,1,1]-uv[:,0,1])*(uv[:,2,0]-uv[:,0,0])
 print(key,'min/max',attrs[key].min(0),attrs[key].max(0),'surface area m2',A.sum(),'sumUV area',np.abs(signed).sum()*.5,'signed',np.sum(signed>0),np.sum(signed<0),'deg',np.sum(np.abs(signed)<1e-14),'UV/metre density ratio p05/50/95',np.percentile(np.sqrt(np.abs(signed)/2/A),[5,50,95]))
q=mat['pbrMetallicRoughness']['baseColorTexture'];im=a['images'][a['textures'][q['index']]['source']];v=a['bufferViews'][im['bufferView']];raw=b[v.get('byteOffset',0):v.get('byteOffset',0)+v['byteLength']];im=Image.open(io.BytesIO(raw));im.save('texture-source-private-preview.png');pix=np.asarray(im);print('actual texture',im.size,im.mode,'hash',hashlib.sha256(raw).hexdigest(),'percentiles',np.percentile(pix.reshape(-1,pix.shape[-1]),[0,1,50,99,100],axis=0),'unique',len(np.unique(pix.reshape(-1,pix.shape[-1]),axis=0)))
