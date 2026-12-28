"""Same successful ordinary Blender renderer, C only, fixed compatible importer order precheck."""
import sys,json
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parent;sys.path.insert(0,str(R))
import render_native_exposure as orig
from glb_io import read,sha
import bpy
import numpy as np
from mathutils import Vector
def main():
 source=Path(sys.argv[sys.argv.index('--')+1]);fr=json.load(open(H/'freeze.json'));assert all(sha(H/k)==v for k,v in fr['files'].items())
 j,b=read(source);orders=[[k for k in p['attributes'] if k.startswith('_')] for m in j['meshes'] for p in m['primitives']];want=[x for x in orders if len(x)>1];assert all(x==want[0] for x in want)
 s=set({});s.update(set(want[0]));actual=list(s);print('NATIVE_IMPORT_ORDER_PREFLIGHT',actual,'expected',want[0],flush=True)
 if actual!=want[0]:print('PRECHECK_SKIP_NO_IMPORT',flush=True);return
 path=H/'C-actual.glb';sc,co,keys,rec=orig.setup(path,'C');out=H/'evaluation'/'native-render-exposure';out.mkdir(exist_ok=True)
 (out/'import-order-receipt.json').write_text(json.dumps(dict(scope='Same exact original native renderer version/settings, stock compatible order precheck independent of shape',expected=want[0],actual=actual,hashes={k:hash(k) for k in actual}),indent=2))
 import time
 for name,yaw,pitch,w,zoom in orig.VIEWS:
  keys['Lips_part'].value=w;bpy.context.view_layer.update()
  target=Vector((0.,-.075,1.48) if zoom else (0.,-.015,1.55));ya,pi=np.deg2rad([yaw,pitch]);eye=Vector((np.sin(ya)*np.cos(pi),-np.cos(ya)*np.cos(pi),np.sin(pi)))
  co.location=target+eye*.65;co.rotation_euler=(target-co.location).to_track_quat('-Z','Y').to_euler();co.data.ortho_scale=.105 if zoom else .25
  f=out/f'C-{name}.png';sc.render.filepath=str(f);t=time.monotonic();bpy.ops.render.render(write_still=True);rec['views'].append(dict(name=name,yaw=yaw,pitch=pitch,weight=w,target=list(target),orthoScale=co.data.ortho_scale,file=f.name,sha256=sha(f),seconds=time.monotonic()-t))
  (out/'C-receipt.json').write_text(json.dumps(rec,indent=2));print('Rendered C',name,flush=True)
if __name__=='__main__':main()
