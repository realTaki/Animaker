"""Exactly four new train-only source observations after locked initial qualification failure."""
import argparse,json,time
from pathlib import Path
import numpy as np
from common import C,ROOT,sha,dump,Raster
from source_private import source_assets,actual_pose
NEW=[[0,40],[0,-40],[180,40],[180,-40]]
def main():
 p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--motion',type=Path,required=True);p.add_argument('--private',type=Path,required=True);p.add_argument('--raster',type=Path,required=True);a=p.parse_args()
 assert not (a.private/'train-v2').exists();assert (a.private/'fit/feasibility-fail.json').exists() and not (a.private/'fit/rest-freeze.json').exists()
 old=a.private/'train/manifest.json';oldh=sha(old);assert oldh=='c9f24d6f1503f57d73c0c736580a30996432c0cb77494cf9c1d131d19741b3d2'
 for n,h in json.loads(old.read_text())['files'].items():assert sha(old.parent/n)==h
 assert sha(a.private/'retarget-private.json')=='22b033057524b49aa774a0df9a3a333d628a43676c5c571fe8094e8392262b3f'
 assert all(v not in C['held_views'] and v not in C['train_views'] for v in NEW)
 t=a.private/'train-v2';t.mkdir();S=source_assets(a.source,a.motion);Q,F=actual_pose(S,{});R=Raster(a.raster);files={};start=time.monotonic()
 for i,v in enumerate(NEW):
  m,d,n,ids=R(Q,F,v,C['train_size']);assert m.any();f=t/f'mask-extra-{i}.npy';np.save(f,m,allow_pickle=False);files[f.name]=sha(f)
 dump(t/'manifest.json',{'source_sha256':C['source_sha256'],'original_train_manifest_sha256':oldh,'amendment_sha256':sha(ROOT/'observation-amendment.md'),'amendment_code_manifest_sha256':sha(ROOT/'amendment.sha256'),'same_retarget_private_sha256':sha(a.private/'retarget-private.json'),'original_train_views':C['train_views'],'extra_train_views':NEW,'source_render_calls_new':4,'source_render_calls_reused':6,'render_elapsed_s':time.monotonic()-start,'files':files,'scope':'Only four actual new development masks; original six and private mapped pose transform hashes preserved; no normals/depth/mesh or held acquisition.'})
 print('revised train manifest',sha(t/'manifest.json'),flush=True)
if __name__=='__main__':main()
