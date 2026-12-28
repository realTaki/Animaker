import numpy as np,sys,json,hashlib,time
from pathlib import Path
D,R=map(Path,sys.argv[1:3]);sys.path.insert(0,str(R/'base/qa'))
from posed_glb import PosedGLB, join
from strict_crossing_gate import cross_exact
m=PosedGLB(D/'manju-rebuild.glb');rows=[]
def gr(parts,k):
 def cat(n):
  n=n.split('/')[0]
  return 'head' if n in ('head','eye.R','eye.L','mouth') else 'hair' if n.startswith('hair.') else 'body'
 p,i,_=join([p for p in parts if cat(p.name)==k]);return p,i
t0=time.monotonic()
for a in m.doc['animations']:
 for t in (.25,.5,.75):
  parts=m.parts(clip=a['name'],time=t);g={k:gr(parts,k) for k in ('head','hair','body')}
  cross={x+' x '+y:len(cross_exact(*g[x],*g[y])) for x,y in [('head','hair'),('body','hair'),('head','body')]}
  rows.append({'clip':a['name'],'time':t,'pairs':cross})
  print(a['name'],t,cross,flush=True)
(D/'pose-contact.json').write_text(json.dumps({'GLBSHA256':hashlib.sha256((D/'manju-rebuild.glb').read_bytes()).hexdigest(),'scope':'9 actual native posed times; category strict noncoplanar triangle crossing pairs; does not prove swept collision or contacts within body/hair categories','rows':rows,'seconds':time.monotonic()-t0},indent=2))
