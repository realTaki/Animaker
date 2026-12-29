import sys,json,base64,hashlib
from pathlib import Path
D=Path(__file__).resolve().parent;R=D.parent;out=Path(sys.argv[1]);canon=Path(sys.argv[2]);sys.path.insert(0,str(canon/'base/qa'))
from posed_glb import PosedGLB
cfg={'assets':{},'sha':{},'expected':{}}
for m in ('source','C','D'):
 p=(D if m=='D'else R/'C-followup' if m=='C'else R)/'private'/f'{m}.glb';b=p.read_bytes();cfg['assets'][m]=base64.b64encode(b).decode();cfg['sha'][m]=hashlib.sha256(b).hexdigest()
 z=PosedGLB(p);cfg['expected'][m]=[]
 for v,c,t in [((.15,.45),None,0),((.55,.9),None,0),((.9,.25),'Bend',.75),((.9,.25),'Side',.75)]:
  cfg['expected'][m].append({s.name.split('/')[0]:s.points.tolist()for s in z.parts(morphs=dict(zip(['Chest_L','Spine_L'],v)),clip=c,time=t)})
(out/'page.html').write_text('<!doctype html><meta charset="utf-8"><script>window.CFG='+json.dumps(cfg,separators=(',',':'))+'</script><script type="module">'+(D/'stock-d-bundle.js').read_text()+'</script>')
