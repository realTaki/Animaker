"""Known fixed native carrier only. Candidate target78 source positions never written here."""
from pathlib import Path
import json
import numpy as np
from source import load,sha
D=Path(__file__).resolve().parent;T=D/'train';d,targets,raw,ctx=load();assert set(raw)=={78};assert 'h17:76' in ctx
z=np.load(T/'scaffold.npz');c=z['centers'];w=max(z['A'].max(),z['B'].max());lo=c.min(0)-[1.2*w+.010,.002,1.2*w+.010];hi=c.max(0)+[1.2*w+.010,.002,1.2*w+.010]
p76,f76=ctx['h17:76'];arrays={'fixed76_P':p76,'fixed76_F':f76};groups={}
for group,include in [('skin_brow',lambda name:name in ['m3','m5']),('other',lambda name:name not in ['m3','m5','h17:76'])]:
 PP=[];FF=[];n=0;records={}
 for name,(p,f)in ctx.items():
  if not include(name):continue
  tr=p[f];mask=((tr.max(1)>=lo)&(tr.min(1)<=hi)).all(1)
  if not mask.any():continue
  g=f[mask];u,iv=np.unique(g,return_inverse=True);PP.append(p[u]);FF.append(iv.reshape(-1,3)+n);n+=len(u);records[name]=len(g)
 assert PP
 arrays[f'{group}_P']=np.vstack(PP);arrays[f'{group}_F']=np.vstack(FF);groups[group]={'native_fixed_family_count':len(records),'cropped_triangles':sum(records.values())}
np.savez_compressed(T/'fixed-carrier.npz',**arrays)
(D/'carrier-receipt.json').write_text(json.dumps({'scope':'True existing fixed source neighbor carrier only; target78 not present; fixed76 all faces; other known context intersecting observed support + conservative margin. No target-native depth/geometry/contact roster used by fit.','known_fixed76_triangles':len(f76),'groups':groups,'carrier_sha256':sha(T/'fixed-carrier.npz')},indent=2));print(groups)
