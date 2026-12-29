"""Use exact original native exporter unmodified on C only."""
import sys,json
from pathlib import Path
D=Path(__file__).resolve().parent;O=Path(sys.argv[1]);sys.path.insert(0,str(O))
import export
for n in ['PC-source-private.npz','PC-source-receipt.json']:
 p=D/n
 if not p.exists():p.symlink_to(O/n)
export.D=D
r=export.make('C-12126','PC',D/'C-selection.npz')
(D/'export-receipt.json').write_text(json.dumps(r,indent=2)+'\n')
print(r)
