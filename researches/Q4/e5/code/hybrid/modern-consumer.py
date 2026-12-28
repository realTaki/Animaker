"""Separate supported Blender consumer qualification, never changes frozen source/candidate meshes."""
import argparse,json,sys,time
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parent;sys.path.insert(0,str(R))
import bpy
from mathutils import Vector
import numpy as np
from glb_io import sha
from render_native_exposure import setup,VIEWS
def main():
 p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);a=p.parse_args(sys.argv[sys.argv.index('--')+1:])
 f=json.loads((H/'modern-protocol.json').read_text());assert bpy.app.version[:3]==(5,2,6)
 ab=json.loads((R/'candidate'/'freeze.json').read_text());c=json.loads((H/'freeze.json').read_text())
 assert all(sha(R/k)==v for k,v in ab['files'].items()) and all(sha(H/k)==v for k,v in c['files'].items())
 out=H/'evaluation'/'modern';out.mkdir(exist_ok=False);rows={}
 files={'source':a.source,'A':R/'candidate'/'A-actual.glb','B':R/'candidate'/'B-actual.glb','C':H/'C-actual.glb'}
 for k,path in files.items():
  assert sha(path)==f['assetSHA256'][k]
  sc,co,keys,rec=setup(path,k)
  print('STOCK_IMPORTED',k,rec['nativeMeshVertices'],rec['nativeMeshTriangles'],rec['nativeShapeMaxMoveM'],flush=True)
  for name,yaw,pitch,w,zoom in (VIEWS[0],VIEWS[-1]):
   keys['Lips_part'].value=w;bpy.context.view_layer.update();target=Vector((0.,-.075,1.48) if zoom else (0.,-.015,1.55));ya,pi=np.deg2rad([yaw,pitch]);eye=Vector((np.sin(ya)*np.cos(pi),-np.cos(ya)*np.cos(pi),np.sin(pi)))
   co.location=target+eye*.65;co.rotation_euler=(target-co.location).to_track_quat('-Z','Y').to_euler();co.data.ortho_scale=.105 if zoom else .25
   file=out/f'{k}-{name}.png';sc.render.filepath=str(file);t=time.monotonic();bpy.ops.render.render(write_still=True);rec['views'].append(dict(name=name,yaw=yaw,pitch=pitch,weight=w,target=list(target),orthoScale=co.data.ortho_scale,file=file.name,sha256=sha(file),seconds=time.monotonic()-t))
  rows[k]=rec;(out/'receipt.json').write_text(json.dumps(dict(protocolSHA256=sha(H/'modern-protocol.json'),version=bpy.app.version_string,buildHash=bpy.app.build_hash.decode(),scope=f['scope'],rows=rows),indent=2))
 print('MODERN_CONSUMER_COMPLETE',flush=True)
if __name__=='__main__':main()
