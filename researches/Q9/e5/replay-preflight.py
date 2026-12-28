"""Replay coordinator only: avoid known hash-order importer infrastructure failure.
Run inside Blender, no source or outcome read before the order check."""
import runpy,sys
from pathlib import Path
args=sys.argv[sys.argv.index('--')+1:];script=Path(args[0]);expected=['__SKINTONEUNCOVERED','__DRAWING'];s=set();s.update(set(expected))
print('CUSTOM_ATTRIBUTE_ORDER',list(s),flush=True)
if list(s)!=expected:
 print('PREIMPORT_INCOMPATIBLE_HASH_ORDER',flush=True);sys.exit(4)
sys.argv=[str(script),'--',*args[1:]]
runpy.run_path(str(script),run_name='__main__')
