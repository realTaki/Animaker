from pathlib import Path
import sys,hashlib,json,os
import numpy as np
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE/'frozen'))
from compositional_hair import camera_basis
from render_views import raster
from PIL import Image
e10=Path(os.environ['ANIMAKE_E10_REPLAY'])
cfg=json.loads((HERE/'camera.json').read_text());gt=np.load(e10/'private_eval/truth_triangles.npy',allow_pickle=False)
assert gt.shape==(2345,3,3);sizes=[v['triangles'] for v in cfg['isolation']];assert sum(sizes)==2345 and len(sizes)==7
ids=np.repeat(np.arange(1,8,dtype=np.uint8),sizes);N=512;target=np.array(cfg['target_m']);scale=cfg['evaluation_scale_px_per_m'];pts=gt.reshape(-1,3);tri=np.arange(len(gt)*3).reshape(-1,3)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def labels(yaw,pitch):
 r,u,f=camera_basis(yaw,pitch);X=pts-target;proj=np.stack([N/2+scale*(X@r),N/2-scale*(X@u),X@f],axis=-1)
 hit,_,near=raster(proj,tri,(N,N),one_sided=False);m=hit>=0;out=np.zeros((N,N),np.uint8);out[m]=ids[hit[m]]
 return out
priv=HERE/'private_eval';priv.mkdir(mode=0o700)
L=[]
for name,C in (('train-truth',[(v,0) for v in cfg['fit_yaws']]),('held11',cfg['held11']),('held8',cfg['held8'])):
 for i,(y,p) in enumerate(C,1):
  a=labels(y,p);truth=np.load(e10/'private_eval'/f'{name}-{i}.npz',allow_pickle=False)
  assert np.array_equal(a>0,truth['mask'])
  np.save(priv/f'{name}-{i}-visible-label.npy',a,allow_pickle=False)
  if name=='train-truth':L.append(a)
L=np.stack(L);counts=np.stack([(L==i).reshape(6,128,4,128,4).sum((2,4)) for i in range(1,8)],axis=-1)
mask=counts.sum(-1)>=8;lab=np.where(mask,np.argmax(counts,-1)+1,0).astype(np.uint8)
native=np.load(e10/'paired-extraction/native.npz',allow_pickle=False)
assert np.array_equal(mask,native['mask128']) and np.array_equal(L>0,native['mask512'])
np.savez_compressed(HERE/'train-visible-packet.npz',mask128=mask,visible_id128=lab)
groups=[{'id':i,'component_triangles':int(z),'actual_training_visible_pixels_512':[int((x==i).sum()) for x in L],'actual_training_visible_pixels_128':[int((x==i).sum()) for x in lab]} for i,z in enumerate(sizes,1)]
rec={'source_sha256':cfg['source_sha256'],'truth_source_sha256':sha(e10/'private_eval/truth_triangles.npy'),'camera_sha256':sha(HERE/'camera.json'),'train_packet_sha256':sha(HERE/'train-visible-packet.npz'),'native_all6_masks_exact':True,'all19_held_masks_exact':True,'labels_visible_only':True,'source_vertex_masses':7,'groups':groups}
(HERE/'visible-preparation.json').write_text(json.dumps(rec,indent=2,sort_keys=True)+'\n')
print(json.dumps(rec,indent=2))
