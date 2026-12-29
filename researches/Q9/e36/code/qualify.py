"""Geometry-only split before candidate transfer and target weight evaluation."""
import argparse,time,hashlib
import numpy as np
from pathlib import Path
from common import *
p=argparse.ArgumentParser();p.add_argument('source');p.add_argument('out',type=Path);a=p.parse_args();D=a.out;D.mkdir(exist_ok=True,parents=True);T=time.monotonic()
m,parts,P,F,V,first,iv,owner,joints,ibm=geom(a.source)
Q=[];donors=[];counts=[]
for o in np.unique(owner):
 ids=np.flatnonzero(owner==o);rank=sorted(ids,key=lambda i:hashlib.sha256(f'animake-Q9-e36-split-v1|{i}'.encode()).digest());nq=len(ids)//3 if len(ids)>=6 else 0
 q=rank[:nq];d=rank[nq:];Q.extend(q);donors.extend(d);counts.append({'owner':int(o),'groups':len(ids),'query':len(q),'donors':len(d)})
Q=np.sort(Q).astype(int);donors=np.sort(donors).astype(int);assert np.array_equal(np.sort(np.r_[Q,donors]),np.arange(len(V))) and not np.intersect1d(Q,donors).size
A,ad=nearest(V,donors,Q,4);B=np.empty_like(A);bd=np.empty_like(ad);otherd=np.empty(len(Q));other=np.empty(len(Q),int)
for row in counts:
 o=row['owner'];where=np.flatnonzero(owner[Q]==o)
 if not len(where):row['risk']=0;continue
 same=donors[owner[donors]==o];opp=donors[owner[donors]!=o];B[where],bd[where]=nearest(V,same,Q[where],4);n,d=nearest(V,opp,Q[where],1);other[where]=n[:,0];otherd[where]=d[:,0]
risk=(otherd<=.003)&(otherd<bd[:,0])
for row in counts:row['risk']=int(np.sum(risk&(owner[Q]==row['owner'])))
vg=m.doc['extensions']['VRM'];roots=sorted({int(i) for g in vg['secondaryAnimation']['boneGroups'] if g.get('comment')=='Hair' for i in g['bones']});assert len(roots)==12 and set(roots)<=set(joints)
names=[m.nodes[i].get('name') for i in roots];assert len(set(names))==len(roots) and all(sum(n.get('name')==k for n in m.nodes)==1 for k in names)
assert not m.doc.get('animations')
rest=move_matrix(m,joints,ibm)
gates={'query_min1000':len(Q)>=1000,'owner_min30':len(set(owner[Q]))>=30,'same_pool_four':all(r['donors']>=4 for r in counts if r['query']),'exact_physical_split_no_leak':not np.intersect1d(Q,donors).size,'geometry_risk_min100':int(risk.sum())>=100,'geometry_risk_owner_min8':len(set(owner[Q[risk]]))>=8,'rest_matrix_error_le1e-6':np.max(abs(rest-np.eye(4)))<=1e-6,'positive_distinct_neighbors':np.min(ad)>0 and np.min(bd)>0,'owner_constraint_exact':np.all(owner[B]==owner[Q,None])}
rec={'source_sha256':SOURCE_SHA,'original_indexed_T':len(F),'raw_selected_V':len(P),'physical_V':len(V),'physical_owners':len(counts),'query_N':len(Q),'donor_N':len(donors),'query_owners':len(set(owner[Q])),'risk_N':int(risk.sum()),'risk_owners':len(set(owner[Q[risk]])),'owner_counts':counts,'joint_count':len(joints),'native_authored_animations':0,'native_declared_hair_roots':len(roots),'common_bind_exact':True,'max_rest_matrix_identity_error':float(np.max(abs(rest-np.eye(4)))),'gates':{k:bool(v)for k,v in gates.items()},'qualified':bool(all(gates.values())),'source_only_elapsed_s':time.monotonic()-T}
np.savez_compressed(D/'private-geometry-roster.npz',queries=Q,donors=donors,owner=owner,group_inverse=iv,A=A,ad=ad,B=B,bd=bd,risk=risk,other=other,otherd=otherd,roots=roots)
rec['private_roster_sha256']=sha(D/'private-geometry-roster.npz');dump(D/'qualification.json',rec)
print({k:v for k,v in rec.items() if k!='owner_counts'})
