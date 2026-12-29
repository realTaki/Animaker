from pathlib import Path
import sys,json,numpy as np
D=Path(__file__).resolve().parent;R=D.parent
sys.path.insert(0,str(R))
import export
export.D=D
a=np.load(R/'private/fit-input.npz');p=np.load(D/'private/D-keys.npz')['keys']
r=export.emit('D',a,p);(D/'export-d-receipt.json').write_text(json.dumps(r,indent=2)+'\n')
