from pathlib import Path
import json
d=json.loads(Path('export-receipt-private.json').read_text())
for k in 'AB':
 del d[k]['original_source_skin_corrected_rows']
Path('export-receipt.json').write_text(json.dumps(d,indent=2)+'\n')
