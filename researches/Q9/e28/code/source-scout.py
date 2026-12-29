"""Native Akane UV seam station / exact common skin support source-only inventory."""
import numpy as np,json
from pathlib import Path
from collections import defaultdict
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
D=np.load(__import__('os').environ['ANIMAKE_NATIVE_HAIR_NPZ']);P=D['P'];F=D['F'];L=D['physical_label'];W=D['denseW']
# Genuine raw boundary edge pairs at same exact physical segment and exactly2 physical triangle incidences.
P0,idx,rev=np.unique(D['original_P'],axis=0,return_index=True,return_inverse=True);Q=P[idx];N=len(Q)
raw=np.sort(np.stack([F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]],axis=1).reshape(-1,2),axis=1);re,ri,rc=np.unique(raw,axis=0,return_inverse=True,return_counts=True)
GE=np.sort(rev[raw],axis=1);pe,pi,pc=np.unique(GE,axis=0,return_inverse=True,return_counts=True);pe2=np.sort(rev[re],axis=1);lookup={tuple(e):i for i,e in enumerate(pe)};gei=np.array([lookup[tuple(e)]for e in pe2]);eligible=(rc==1)&(pc[gei]==2);d=defaultdict(list)
for e,j,ok in zip(re,gei,eligible):
 if ok:d[int(j)].append(e)
s=[];pair={}
for j,ee in d.items():
 if len(ee)!=2 or pe[j,0]==pe[j,1]:continue
 u,v=pe[j];a,b=ee
 # Map to same physical endpoints and exact weights. Candidate native shared rest domain only.
 a=a if rev[a[0]]==u else a[::-1];b=b if rev[b[0]]==u else b[::-1]
 if np.array_equal(P[a],P[b]) and np.array_equal(W[a],W[b]):
  s.append((u,v));pair[tuple((u,v))]=(a.tolist(),b.tolist())
s=np.array(s);degree=np.bincount(s.ravel(),minlength=N);g=defaultdict(list)
for u,v in s:g[int(u)].append(int(v));g[int(v)].append(int(u))
seen=set();paths=[]
# Maximal nonbranching chains along actual raw shared boundaries; cycles separately skipped.
for a,adj in g.items():
 if len(adj)==2:continue
 for b in adj:
  key=tuple(sorted((a,b)))
  if key in seen:continue
  row=[a,b];seen.add(key)
  while len(g[row[-1]])==2:
   nxt=next(v for v in g[row[-1]]if v!=row[-2]);key=tuple(sorted((row[-1],nxt)))
   if key in seen:break
   seen.add(key);row.append(nxt)
  if len(row)>=5:paths.append(row)
out=[];owner=np.zeros(N,int)
for j in range(len(F)):owner[rev[F[j]]]=L[j]
for row in paths:
 p=Q[row]*1000;w=W[idx[row]];length=float(np.linalg.norm(np.diff(p,axis=0),axis=1).sum());chord=float(np.linalg.norm(p[-1]-p[0]));var=float(np.max(np.abs(w-w[0]).sum(1)));localvar=float(np.max(np.abs(np.diff(w,axis=0)).sum(1)));owners=np.unique(owner[row]).tolist();out.append({'ID':len(out),'stations':len(row),'length_mm':length,'chord_length_mm':chord,'curvature_ratio':length/max(chord,1e-9),'actual_skin_weight_L1_span':var,'max_adjacent_weight_L1':localvar,'native_masses':owners,'private_indices':row})
out.sort(key=lambda z:(z['actual_skin_weight_L1_span'],z['stations']),reverse=True)
print('seam segments',len(s),'chains>=5',len(paths),'top by transform variability')
for z in out[:18]:print({k:v for k,v in z.items()if k!='private_indices'})
Path('private-seam-inventory.json').write_text(json.dumps({'same_physical_native_edge_pairs':len(s),'maximal_nonbranching_paths_at_least5':len(paths),'paths':out},indent=2))
