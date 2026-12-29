"""Actual cross-digit nearby high-confidence surface seed geometry, not predicted W."""
from pathlib import Path
import numpy as np,json
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
D=Path(__file__).resolve().parent
s=np.load(D/'private-source-geometry.npz');w=np.load(D/'private-source-owner-seeds.npz');P=s['P'];E=w['E'];L=np.linalg.norm(P[E[:,0]]-P[E[:,1]],axis=1);G=coo_matrix((np.r_[L,L],(np.r_[E[:,0],E[:,1]],np.r_[E[:,1],E[:,0]])),shape=(len(P),len(P))).tocsr()
sd=w['source_seed_idx'];so=w['source_seed_owner'];d=sd[so<15];l=so[so<15]//3
pairs=[]
for k in range(5):
 A=d[l==k];B=d[l!=k];dist,j=cKDTree(P[B]).query(P[A])
 for z in np.flatnonzero(dist<=.02):
  a=int(A[z]);b=int(B[j[z]]);pairs.append((int(k),a,b,float(dist[z])*1000))
rows=[]
for g,a,b,e in pairs:
 t=float(dijkstra(G,indices=a,directed=False,limit=.2)[b]*1000);rows.append((e,t))
r=np.asarray(rows);out={'scope':'deterministic nearest different-anatomical-digit seed of each actually qualified source surface anchor; directed per-seed queries, not statistical independence; no original donor interior W or candidate','actual_counts':{}}
for bound in [5,10,15,20]:
 n=r[:,0]<=bound
 out['actual_counts'][str(bound)]={'directed_queries':int(n.sum()),'graph_distance_ge20mm':int(np.sum(n&(r[:,1]>=20))),'graph_distance_ge2_times_euclidean':int(np.sum(n&(r[:,1]>=2*r[:,0]))),'max_graph_to_euclidean':float(np.max(r[n,1]/r[n,0]))}
out['smallest_seed_gap_mm']=float(r[:,0].min())
(D/'actual-cross-digit-geodesic-risk.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out,indent=2))
