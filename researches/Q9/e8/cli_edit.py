"""Shared actual edit logic invoked by fresh CLI or batch, no transport-specific geometry."""
import sys,json,time
from pathlib import Path
root,stage_json,output,receipt=sys.argv[sys.argv.index('--')+1:];sys.path.insert(0,root)
from edit_ops import perform,save_result
stages=json.loads(stage_json);rows=[perform(k)for k in stages];saved=save_result(output)
Path(receipt).write_text(json.dumps({'steps':rows,'save':saved},indent=2,allow_nan=False)+'\n')
print('EDIT_RECEIPT',rows,saved,flush=True)
