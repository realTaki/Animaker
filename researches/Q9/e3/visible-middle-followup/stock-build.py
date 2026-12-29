import sys,json,base64,hashlib,numpy as np
from pathlib import Path
D=Path(__file__).resolve().parent;out=Path(sys.argv[1]);canon=Path(sys.argv[2]);sys.path.insert(0,str(canon/'base/qa'))
from posed_glb import PosedGLB
cfg={'assets':{},'sha':{},'expected':{},'origins':{}}
for k in ('source','A','B'):
 p=D/'private'/f'{k}.glb';raw=p.read_bytes();cfg['assets'][k]=base64.b64encode(raw).decode();cfg['sha'][k]=hashlib.sha256(raw).hexdigest();cfg['expected'][k]=[]
 z=PosedGLB(p)
 for pose in ('rest','rest','Bend90','RaiseFlex'):
  v={q.name.split('/')[0]:q.points for q in z.parts(clip=None if pose=='rest'else pose,time=0 if pose=='rest'else 1)}
  cfg['expected'][k].append({n:q.tolist()for n,q in v.items()})
  if k=='source':
   maps=np.load(D/'private/source-rawmap.npz')['C_armcover_raw'];_,ix=np.unique(maps,return_index=True);cfg['origins'][pose]=v['C_armcover'][ix].mean(0).tolist()
(out/'page.html').write_text('<!doctype html><meta charset="utf-8"><script>window.CFG='+json.dumps(cfg,separators=(',',':'))+'</script><script type="module">'+(D/'stock-bundle.js').read_text()+'</script>')
