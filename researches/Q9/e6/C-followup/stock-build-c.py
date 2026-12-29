import sys,json,base64,hashlib
from pathlib import Path
D=Path(__file__).resolve().parent;R=D.parent;out=Path(sys.argv[1]);canon=Path(sys.argv[2]);sys.path.insert(0,str(canon/'base/qa'))
from posed_glb import PosedGLB
cfg={'assets':{},'sha':{},'expected':{}}
for m in ('source','B','C'):
 p=(D if m=='C' else R)/'private'/f'{m}.glb';b=p.read_bytes();cfg['assets'][m]=base64.b64encode(b).decode();cfg['sha'][m]=hashlib.sha256(b).hexdigest()
 z=PosedGLB(p);cfg['expected'][m]=[]
 for v,c in [((.8,.2),None),((.8,.8),None),((.8,.2),'Bend'),((.2,.8),'Side')]:
  cfg['expected'][m].append({s.name.split('/')[0]:s.points.tolist()for s in z.parts(morphs=dict(zip(['Chest_L','Spine_L'],v)),clip=c,time=.5 if c else 0)})
(out/'page.html').write_text('<!doctype html><meta charset="utf-8"><script>window.CFG='+json.dumps(cfg,separators=(',',':'))+'</script><script type="module">'+(D/'stock-c-bundle.js').read_text()+'</script>')
