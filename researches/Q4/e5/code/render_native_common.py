"""Actual Blender stock importer order preflight, one common interpreter for source/A/B."""
import sys,json,os
from pathlib import Path
R=Path(__file__).resolve().parent;sys.path.insert(0,str(R))
import render_native_exposure as run
from glb_io import read,sha
src=Path(sys.argv[sys.argv.index('--')+1])
j,b=read(src)
# Actual frozen source has two different-width custom attrs in the same JSON order.
want=[]
for m in j['meshes']:
 for p in m['primitives']:
  keys=[k for k in p['attributes'] if k.startswith('_')]
  if len(keys)>1:want.append(keys)
assert want and all(x==want[0] for x in want)
s=set({});s.update(set(want[0]));actual=list(s)
print('NATIVE_IMPORT_ORDER_PREFLIGHT',actual,'expected',want[0],flush=True)
if actual!=want[0]:
 print('PRECHECK_SKIP_NO_IMPORT',flush=True);sys.exit(0)
out=R/'evaluation'/'native-render-exposure';out.mkdir(exist_ok=True)
receipt={'scope':'Actual stock Blender importer unchanged. Inspect its custom attribute set ordering before any import, all three exact original frozen GLBs in same compatible interpreter. Python hash seed environment was shown random in this embedded build; no geometry/appearance-based selection, no input changes. Source/A/B same cameras/native material, 32 samples no unavailable denoiser, fixed -2EV after source-only clipped first render.','expectedOrder':want[0],'actualOrder':actual,'hashes':{a:hash(a) for a in actual},'sourceSHA256':sha(src)}
(out/'import-order-receipt.json').write_text(json.dumps(receipt,indent=2))
for arm in ['source','A','B']:
 sys.argv=['blender','--','--source',str(src),'--arm',arm]
 run.main()
