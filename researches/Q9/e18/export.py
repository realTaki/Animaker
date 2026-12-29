"""Existing native standard encoder, same torso diagnostic clips, source and context optional evaluator-only."""
import sys,json,importlib.util
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parent;E14=Path(sys.argv[1]);s=importlib.util.spec_from_file_location('native',E14/'export.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m);m.D=D
m.poses=lambda:{'TorsoBend_X':{'Spine':('x',20),'Chest':('x',10)},'TorsoSide_Z':{'Spine':('z',15),'Chest':('z',10)}}
rig=dict(np.load(D/'observation/rim-rig.npz'))
if '--truth'in sys.argv:
 a=np.load(D/'eval-private/source.npz');cu=a['cuff'];r=m.export('truth',a['P'],a['F'],a['W'],cu,np.arange(len(cu)),rig);x=m.export('context',a['context_P'],a['context_F'],a['context_W'],np.empty(0,int),np.empty(0,int),rig);(D/'eval-private/truth-export.json').write_text(json.dumps({'truth':r,'context':x},indent=2)+'\n')
else:
 out={}
 for k in ['A','C']:
  a=np.load(D/(k+'-geometry.npz'));cu=a['cuff'];out[k]=m.export(k,a['P'],a['F'],a['W'],cu,np.arange(len(cu)),rig);print(k,out[k]['GLB_sha256'])
 (D/'export-receipt.json').write_text(json.dumps(out,indent=2)+'\n')
