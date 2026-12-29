"""Source-only actual native full sleeve section topology, not candidate fit."""
from pathlib import Path
import numpy as np,json
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import ConvexHull
d=np.load('private-material3.npz');P=d['P']*1000;F=d['F'];L=d['labels']
def section(p,f,s):
 t=p[f];seg=[]
 for tri in t:
  q=[]
  for i in [0,1,2]:
   a,b=tri[i],tri[(i+1)%3]
   if (a[0]<s<b[0])or(b[0]<s<a[0]):q.append((a+(s-a[0])/(b[0]-a[0])*(b-a))[[1,2]])
  if len(q)==2:seg.append(q)
 if not seg:return None
 pts=np.asarray(seg).reshape(-1,2);v,ii,iv=np.unique(np.round(pts,5),axis=0,return_index=True,return_inverse=True);v=pts[ii];edges=iv.reshape(-1,2);n,l=connected_components(coo_matrix((np.ones(len(edges)),tuple(edges.T)),shape=(len(v),len(v))).tocsr(),directed=False);dg=np.bincount(edges.ravel(),minlength=len(v));ret=[]
 for k in range(n):
  id0=np.where(l==k)[0];p0=v[id0];adj={int(i):[]for i in id0}
  for a,b in edges:
   if a in adj:adj[int(a)].append(int(b));adj[int(b)].append(int(a))
  if any(len(x)!=2 for x in adj.values()):ret.append(None);continue
  start=int(id0[0]);seq=[start,adj[start][0]]
  while seq[-1]!=start:
   a,b=seq[-2:];nxt=adj[b][0]if adj[b][0]!=a else adj[b][1];seq.append(nxt)
   if len(seq)>len(id0)+1:break
  if seq[-1]!=start:ret.append(None);continue
  t=v[seq[:-1]];a0=float(abs(np.cross(t,np.roll(t,-1,axis=0)).sum()/2));h=ConvexHull(t);ret.append({'area_mm2':a0,'convex_hull_mm2':float(h.volume),'convexity':a0/h.volume,'span_mm':np.ptp(t,axis=0).tolist(),'center_mm':t.mean(0).tolist()})
 return sorted([a for a in ret if a],key=lambda r:-r['area_mm2'])
out=[]
for k in [1,2]:
 f=F[L==k];x=P[np.unique(f),0];rows=[]
 for i,t in enumerate(np.linspace(.05,.95,19)):
  s=x.min()+t*np.ptp(x);r=section(P,f,s);rows.append({'station':i,'frac':float(t),'closed_loop_count':len(r)if r else 0,'sections':r})
  print(k,i,round(s,2),len(r)if r else 0,[(round(q['area_mm2']),round(q['convexity'],3))for q in r]if r else None)
 out.append({'component':k,'true_section_rows':rows})
Path('private-native-sleeve-sections.json').write_text(json.dumps(out,indent=2))
