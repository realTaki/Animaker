"""Reuse exact original standard GLB encoder, substitute only native torso diagnostic clips."""
import sys,json,importlib.util,hashlib
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parent;E14=Path(sys.argv[1]);spec=importlib.util.spec_from_file_location('native',E14/'export.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);m.D=D
m.poses=lambda:{'TorsoBend_X':{'Spine':('x',20),'Chest':('x',10)},'TorsoSide_Z':{'Spine':('z',15),'Chest':('z',10)}}
rig=dict(np.load(D/'observation/rig-only.npz'))
if '--truth'in sys.argv:
 a=np.load(D/'eval-private/source.npz');cu=np.r_[a['cuff0'],a['cuff1']]
 r=m.export('truth',a['P'],a['F'],a['W'],cu,np.arange(len(cu)),rig);x=m.export('context',a['context_P'],a['context_F'],a['context_W'],np.empty(0,int),np.empty(0,int),rig)
 (D/'eval-private/truth-export.json').write_text(json.dumps({'truth':r,'context':x},indent=2)+'\n')
else:
 out={}
 for k in 'AB':
  a=np.load(D/(k+'-geometry.npz'));cu=np.r_[a['cuff0'],a['cuff1']];oo=np.r_[a['order0'],a['order1']+len(a['cuff0'])];r=m.export(k,a['P'],a['F'],a['W'],cu,oo,rig);out[k]=r;print(k,r['GLB_sha256'],r['T'])
 (D/'export-receipt.json').write_text(json.dumps(out,indent=2)+'\n')
