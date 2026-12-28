import sys,json,hashlib
from pathlib import Path
root,out,cap=sys.argv[sys.argv.index('--')+1:];sys.path.insert(0,root);from snapshot import inventory,evaluated_world,json_digest
s=inventory();r={'inventory':s,'inventory_sha256':json_digest(s),'evaluated':evaluated_world(cap or None)}
Path(out).write_text(json.dumps(r,indent=2,allow_nan=False)+'\n')
