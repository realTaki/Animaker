"""Prepare calibrated actual source masks and separately seal mapped pose transforms. Fitter only reads train."""
from pathlib import Path
import argparse,hashlib,sys
import numpy as np
from common import C,sha,dump,Raster
from source_private import source_assets,actual_pose,target_transforms
def main():
 p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--motion',type=Path,required=True);p.add_argument('--private',type=Path,required=True);p.add_argument('--raster',type=Path,required=True);a=p.parse_args()
 assert not (a.private/'train').exists() and not (a.private/'retarget-private.json').exists()
 t=a.private/'train';t.mkdir(parents=True)
 S=source_assets(a.source,a.motion);Q,F=actual_pose(S,{})
 R=Raster(a.raster);files={}
 for i,view in enumerate(C['train_views']):
  m,d,n,ids=R(Q,F,view,C['train_size']);assert m.any()
  dst=t/f'mask-{i}.npy';np.save(dst,m,allow_pickle=False);files[dst.name]=sha(dst)
 dump(t/'rig.json',{'frame':S['frame'],'anchors':S['anchors'],'scope':'Known metric semantic rest joints; no source mesh/weights/depth/normals.'});files['rig.json']=sha(t/'rig.json')
 dump(t/'manifest.json',{'source_sha256':C['source_sha256'],'train_views':C['train_views'],'resolution':C['train_size'],'files':files,'scope':'Actual isolated skin masks & known native anatomical rest joint anchors, source P/I and skin arrays absent.'})
 # Freeze native mapped rotations before candidate fitting, stored outside fitter directory.
 dump(a.private/'retarget-private.json',target_transforms(S))
 print('train observations',sha(t/'manifest.json'),'private retarget',sha(a.private/'retarget-private.json'),flush=True)
if __name__=='__main__':main()
