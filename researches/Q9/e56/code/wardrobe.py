"""Exact actual CC0 Akane original Q Mobile native merged clothes dictionary and calibrated ordinary RGB renderer."""
from pathlib import Path
import sys,zipfile,tarfile,re,json,hashlib,itertools,numpy as np
from PIL import Image
from io import BytesIO
from scipy.ndimage import binary_erosion
import os
R=Path(os.environ['ANIMAKE_Q9E56_REPO']);S=Path(os.environ['ANIMAKE_Q9E56_SRC']);sys.path[:0]=[os.environ['ANIMAKE_Q9E56_DEPS'],str(R)]
from donor_probe import mesh_data,components
from base.qa.render_views import Camera,raster
D=Path(__file__).resolve().parent;Z=S/'private/akane_ver1.0.zip';sha=lambda x:hashlib.sha256(x).hexdigest()
KEYS=('C_jacket_off','leg_cover_off','sandal_OFF');TRAIN=(90,100);HELD=(-65,-35,0,35,65,140);NTRAIN=448;NHELD=512;CENTER=(0,.77,.025);SPAN=1.66
STATES=tuple(itertools.product((0,1),repeat=3))
def hfile(p):return sha(Path(p).read_bytes())
def wr(p,o):Path(p).write_text(json.dumps(o,indent=2)+'\n')
def read_rgb(p):return np.asarray(Image.open(p).convert('RGB'))
def model():
 with zipfile.ZipFile(Z)as z:
  raw=z.read(next(n for n in z.namelist()if n.endswith('/Q_akane.fbx')));tx=z.read(next(n for n in z.namelist()if n.endswith('/EX3_Q.png')))
 assert sha(raw)=='0f625216aab80d18de6b9f54672cc6ed834956bd95037e499e67c270bb38579b'
 assert sha(tx)=='1d9299fda1a2922ce3d6eb77f6d4113cfc4fbe53716dd2e7abef04c91f40594c'
 g=mesh_data(raw);b=g['Body'];c=g['clothes'];tex=np.asarray(Image.open(BytesIO(tx)).convert('RGBA'));assert np.all(tex[:,:,3]==255)
 assert len(b['P'])==5633 and len(b['T'])==9918 and len(c['P'])==2765 and len(c['T'])==5022
 assert all(k in c['shapes'] for k in KEYS)
 ds=np.stack([c['shapes'][k]for k in KEYS])
 return {'bodyP':b['P'],'bodyF':b['T'],'bodyUV':b['TU'],'clothesP':c['P'],'clothesF':c['T'],'clothesUV':c['TU'],'tex':tex[:,:,:3],'ds':ds}
def points(m,state):
 state=np.asarray(state,dtype=int);assert state.shape==(3,)and np.all((state==0)|(state==1))
 return m['clothesP']+np.einsum('i,ijk->jk',state,m['ds'])
def render(m,clothes,y,n):
 cam=Camera(CENTER,SPAN,y,0,(n,n));P=np.vstack((m['bodyP'],clothes));I=np.vstack((m['bodyF'],m['clothesF']+len(m['bodyP'])));U=np.concatenate((m['bodyUV'],m['clothesUV']))
 h,bc,dep=raster(cam(P),I,cam.size,one_sided=False);ok=h>=0;im=np.full((n,n,3),240,np.uint8);uv=np.einsum('ni,nij->nj',bc[ok],U[h[ok]]);tx=m['tex'];xx=np.clip(np.floor(uv[:,0]*tx.shape[1]).astype(int),0,tx.shape[1]-1);yy=np.clip(np.floor((1-uv[:,1])*tx.shape[0]).astype(int),0,tx.shape[0]-1);im[ok]=tx[yy,xx]
 return im,h
def mask(im):return np.any(im!=240,axis=2)
def changed(a,b):return np.max(abs(a.astype(np.int16)-b.astype(np.int16)),axis=2)>4
def edge_count(m):return int(np.count_nonzero(m&~binary_erosion(m,np.ones((3,3),bool),border_value=0)))
def loss(a,b):
 return {'silhouetteXOR':int(np.count_nonzero(mask(a)^mask(b))),'ordinaryRGBL1PixelEq':float(np.abs(a.astype(np.int32)-b.astype(np.int32)).sum()/765)}
def iou(a,b):
 x=mask(a);y=mask(b);return float((x&y).sum()/max((x|y).sum(),1))
def read_cache(path):
 with np.load(path,allow_pickle=False)as q:return {k:q[k]for k in q.files}
def source_clips():
 paths={};assets={}
 with zipfile.ZipFile(Z)as z,z.open(next(n for n in z.namelist()if n.endswith('.unitypackage')))as f,tarfile.open(fileobj=f,mode='r|gz')as t:
  for x in t:
   if not x.isfile():continue
   k,_,ext=x.name.partition('/')
   if ext=='pathname'and x.size<4096:paths[k]=t.extractfile(x).read().decode(errors='replace')
   if ext=='asset'and x.size<500000:
    a=t.extractfile(x).read()
    if a.startswith(b'%YAML')and b'AnimationClip:'in a:assets[k]=a
 return {p.split('/')[-1]:assets[k]for k,p in paths.items()if k in assets and '/animation/Costume/'in p}
def source_curve_value(a,key):
 t=a.decode();t=t[t.index('m_FloatCurves:'):t.index('m_PPtrCurves:')]
 rr=[b for b in t.split('  - serializedVersion: 2')[1:]if re.search(r'attribute: blendShape\.'+re.escape(key)+r'\s*$',b,re.M)and re.search(r'path: clothes\s*$',b,re.M)]
 assert len(rr)==1;v=re.findall(r'\bvalue: ([^\n]+)',rr[0]);assert len(v)==1 and re.findall(r'\btime: ([^\n]+)',rr[0])==['0']
 return float(v[0])
