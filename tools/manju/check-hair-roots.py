"""Exact local point-to-other-mesh triangle root-distance viability test.
Root overlap with a scalp or inner strand is intentional and does not imply
all hair assemblies are collision free. Distances are a conservative contact
indicator; visible facial intersections are checked separately."""
import argparse,json,sys
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
p=argparse.ArgumentParser();p.add_argument('input',type=Path);p.add_argument('out',type=Path);p.add_argument('--check',action='store_true');a=p.parse_args()
root=Path(__file__).resolve().parents[2];sys.path.insert(0,str(root/'base/fitting'));from tangent_relax import closest_triangle
D=json.loads(a.input.read_text());P=[np.array(v,float) for v in D['P']];F=[np.array([t for f in mesh for t in [[f[0],f[i],f[i+1]] for i in range(1,len(f)-1)]],int) for mesh in D['F']];rep=D['report']
allV=np.concatenate(P);labels=np.concatenate([np.full(len(v),i) for i,v in enumerate(P)]);local=np.concatenate([np.arange(len(v)) for v in P]);tree=cKDTree(allV)
inc=[[] for _ in P]
for i,(v,f) in enumerate(zip(P,F)):
 inc[i]=[[] for _ in v]
 for j,tri in enumerate(f):
  for x in tri:inc[i][x].append(j)
rows=[]
for i,(p,f,r) in enumerate(zip(P,F,rep)):
 if i==0:continue
 around=r['around'];samples=np.r_[p[:around],p[[-2]]];ds=[];near=[];targets=[]
 for q in samples:
  dist,ids=tree.query(q,k=min(200,len(allV)));
  # At least one nearby candidate from another physical part. Then compute
  # nearest point on the actual incident triangles, not only nearest vertex.
  may={}
  for j in np.atleast_1d(ids):
   k=labels[j]
   if k!=i:may.setdefault(k,set()).update(inc[k][local[j]])
  best=1e6;N=-1;bestQ=None
  for k,isf in may.items():
   Q=closest_triangle(q,P[k][F[k][list(isf)]]);v=np.linalg.norm(q-Q)
   if v<best:best=v;N=k;bestQ=Q
  ds.append(best);near.append(N);targets.append(bestQ.tolist() if bestQ is not None else None)
 rows.append({'name':r['name'],'layer':r['layer'],'min_contact_H':float(np.min(ds)),'median_contact_H':float(np.median(ds)),'nearest_part':D['names'][near[int(np.argmin(ds))]] if min(ds)<1e5 else None,'root_center':samples[-1].tolist(),'center_contact_point':targets[-1],'center_contact_H':ds[-1]})
out={'roots':len(rows),'within_03H':sum(r['min_contact_H']<.03 for r in rows),'separated_candidates':[r for r in rows if r['min_contact_H']>=.03],'rows':rows}
a.out.write_text(json.dumps(out,indent=2));print(json.dumps({k:v for k,v in out.items() if k!='rows'},indent=2))

if a.check and out['separated_candidates']:sys.exit(1)
