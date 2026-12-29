"""Actual v2 geometry diagnostic only, same spatial rails and exact longitudinal
roster. Change across-section u roster + matching physical cell diagonal on
oppositely oriented faces; no role fit or source observation change."""
import json,sys,hashlib
from pathlib import Path
from collections import Counter
import numpy as np
D=Path(__file__).resolve().parent.parent;R=Path(__import__('os').path.expandvars('${ANIMAKE_REPO}'));sys.path.insert(0,str(R/'base/qa'))
from strict_crossing_gate import exact
out={}
for v in ['v2','v2-matched-diagnostic','v3']:
 f=D/'run'/('new-hair-meshes-'+v+'.json');M=json.loads(f.read_text());rows=[]
 for m in M:
  P=np.asarray(m['positions'],dtype='f4').astype(float);F=np.asarray(m['indices'],int);q=exact(P,F,np.ones(len(F),bool))
  edges=Counter((min(a,b),max(a,b))for t in F for a,b in zip(t,np.roll(t,-1)));direct=Counter((a,b)for t in F for a,b in zip(t,np.roll(t,-1)))
  oriented=sum(1 for a,b in edges if direct[a,b]!=1 or direct[b,a]!=1)
  v6=np.einsum('ij,ij->i',P[F[:,0]],np.cross(P[F[:,1]],P[F[:,2]])).sum()
  rows.append(dict(name=m['name'],triangles=len(F),self_pairs=len(q),nonmanifold_edges=sum(c!=2 for c in edges.values()),bad_winding_edges=oriented,signed_volume=float(v6/6),euler=len(P)-len(edges)+len(F)))
 out[v]={'source_sha256':hashlib.sha256(f.read_bytes()).hexdigest(),'mesh_count':len(rows),'triangles':sum(x['triangles']for x in rows),'self_pairs':sum(x['self_pairs']for x in rows),'nonmanifold_edges':sum(x['nonmanifold_edges']for x in rows),'bad_winding_edges':sum(x['bad_winding_edges']for x in rows),'nonpositive_volume_count':sum(x['signed_volume']<=0 for x in rows),'euler2_count':sum(x['euler']==2 for x in rows),'rows':rows}
(D/'run/matched-diagonal-check.json').write_text(json.dumps(out,indent=2));print(json.dumps({k:{a:b for a,b in v.items()if a!='rows'}for k,v in out.items()},indent=2))
