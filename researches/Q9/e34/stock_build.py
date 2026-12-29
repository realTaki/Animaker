import sys,json,base64,numpy as np
from constants import *
from dq_native import Wrist,PosedGLB,held
enc=lambda b:base64.b64encode(b).decode()
g=PosedGLB(SOURCE);w=Wrist(g);H=held(g);read=[]
for c,rr in H.items():
 for z,kind in [(r['time'],'held')for r in rr]+[(0.,'control-start'),(g.clip_length(c),'control-end')]:
  p,_,_=w.direct(c,z);read.append({'clip':c,'time':z,'kind':kind,'expected':enc(np.ascontiguousarray(p,'<f4').tobytes())})
board=[]
for c,fr in [('Guard',7),('Run_Guard',6),('Guard',35)]:
 z=next(r for r in H[c]if r['frame60']==fr);center,B=w.camera(c,z['time']);board.append({'clip':c,'time':z['time'],'center':center.tolist(),'directions':[B[:,2].tolist(),B[:,0].tolist()],'up':B[:,1].tolist()})
cfg={'assets':{'A':enc(SOURCE.read_bytes()),'B':enc((D/'private-B.glb').read_bytes())},'torsoMesh':w.jdoc['mesh'],'ids':w.ids.tolist(),'readback':read,'boardFrames':board}
path=Path(sys.argv[1]);path.joinpath('page.html').write_text('<!doctype html><meta charset="utf-8"><script>window.CFG='+json.dumps(cfg,separators=(',',':'))+'</script><script type="module">'+(D/'stock-bundle.js').read_text()+'</script>')
