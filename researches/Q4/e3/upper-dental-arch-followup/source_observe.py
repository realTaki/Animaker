"""Privately produce only training masks and geometric camera normal maps."""
import argparse
from pathlib import Path
import numpy as np
from common import C,sha,dump,Raster
from inspect_vrm import read_glb,accessor
from qualify import islands

def load_upper(path):
 assert sha(path)==C['source_sha256']
 g,b=read_glb(path);n=g['nodes'][0];me=g['meshes'][n['mesh']];pr=me['primitives'][0];assert g['materials'][pr['material']]['name']=='N00_000_00_FaceMouth_00_FACE'
 P=accessor(g,b,pr['attributes']['POSITION']).astype(float);F=accessor(g,b,pr['indices']).reshape(-1,3).astype(int)
 P[:,[0,2]]*=-1
 k=me['extras']['targetNames'].index('Fcl_HA_Fung1_Up');d=accessor(g,b,pr['targets'][k]['POSITION']);comps=islands(P,F)
 eligible=[f for f in comps if len(f)==384 and np.max(np.linalg.norm(d[np.unique(f)],axis=1))>1e-3];assert len(eligible)==1
 F=eligible[0];idx=np.unique(F);Q,W=np.unique(P[idx],axis=0,return_inverse=True);mp=np.full(len(P),-1);mp[idx]=W
 assert len(Q)==213
 return Q*1000-np.array(C['camera_origin_source_mm']),mp[F].astype(np.int32)
def main():
 a=argparse.ArgumentParser();a.add_argument('--source',type=Path,required=True);a.add_argument('--out',type=Path,required=True);a.add_argument('--raster',type=Path,required=True);a=a.parse_args()
 assert not a.out.exists();a.out.mkdir(parents=True)
 P,F=load_upper(a.source);r=Raster(a.raster);files={}
 for k,v in enumerate(C['train_views']):
  m,d,n,i=r(P,F,v,C['fit_resolution']);assert m.any() and np.min(n[m,2])>0
  for tag,x in [('mask',m),('normal',n)]:
   f=a.out/f'{tag}{k}.npy';np.save(f,x,allow_pickle=False);files[f.name]=sha(f)
 dump(a.out/'observations.json',{'source_sha256':C['source_sha256'],'camera_origin_source_mm':C['camera_origin_source_mm'],'view_angles':C['train_views'],'size':C['fit_resolution'],'files':files,'observation_scope':'True isolated upper arch training mask and camera-space geometric facet normals only; no depth/triangle IDs/vertices.'})
 print('training input',sha(a.out/'observations.json'))
if __name__=='__main__':main()
