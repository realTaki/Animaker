"""Original A/B standard native exporter unchanged, D only."""
import importlib.util,sys,json
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parent;AB=Path(sys.argv[1]);spec=importlib.util.spec_from_file_location('native',AB/'export.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);m.D=D
rig=dict(np.load(AB/'observation/rig-only.npz'));a=np.load(D/'D-geometry.npz');cu=np.r_[a['cuff0'],a['cuff1']];oo=np.r_[a['order0'],a['order1']+len(a['cuff0'])];r=m.export('D',a['P'],a['F'],a['W'],cu,oo,rig);(D/'export-receipt.json').write_text(json.dumps(r,indent=2)+'\n');print(r['GLB_sha256'],r['T'])
