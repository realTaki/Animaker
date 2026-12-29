"""Actual native 4-cycle eyelid band, paired ring semantics, fixed outer and canthi."""
import json,hashlib,sys
from pathlib import Path
from collections import defaultdict,deque,Counter
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
D=Path(__file__).parent;sys.path.insert(0,__import__('os').path.expandvars('${ANIMAKE_REPO}'))
from base.qa.posed_glb import PosedGLB
P=Path(__import__('os').path.expandvars('${ANIMAKE_MANJU_INDEPENDENT_LID_WORK}/candidate.glb'));sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(P)=='b10806490f415fa7e163a58f326cfdcbc7daae7e98d5e92cb8f1fdd1f43fa49d'
A=PosedGLB(P);mp=json.loads((D/'private-native-rings.json').read_text());cp=json.loads((D/'private-chart.json').read_text())
p=next(p for i,k,n,p in A.surfaces()if n=='head/0');h=A.array(p['attributes']['POSITION']);F=A.triangles('head/0',p);Q,inv=np.unique(h,axis=0,return_inverse=True);G=inv[F];adj=defaultdict(set)
for i,j,k in G:adj[i].update((j,k));adj[j].update((i,k));adj[k].update((i,j))
E=np.unique(np.sort(np.vstack((G[:,[0,1]],G[:,[1,2]],G[:,[2,0]])),axis=1),axis=0)
dd=np.linalg.norm(Q[E[:,0]]-Q[E[:,1]],axis=1)*1000;graph=coo_matrix((np.r_[dd,dd],(np.r_[E[:,0],E[:,1]],np.r_[E[:,1],E[:,0]])),shape=(len(Q),len(Q))).tocsr()
private={};rows={};support=set()
def area(r):return abs(float(np.sum(r[:,0]*np.roll(r[:,1],-1)-r[:,1]*np.roll(r[:,0],-1))))/2
for s in ('R','L'):
 r0=inv[mp[s]['skin_raw_ids']];d={int(i):0 for i in r0};todo=deque(r0.tolist())
 while todo:
  u=todo.popleft()
  if d[u]>=4:continue
  for v in adj[u]:
   if v not in d:d[v]=d[u]+1;todo.append(v)
 order={0:r0}
 for k in (1,2,3,4):
  layer=set(i for i,v in d.items()if v==k);assert len(layer)==36 and all(len(adj[i]&layer)==2 for i in layer)
  first=min(layer);prev=None;cur=first;seq=[]
  while True:
   seq.append(cur);nxt=min((adj[cur]&layer)-({prev}if prev is not None else set()))
   if nxt==first:break
   assert nxt not in seq
   prev,cur=cur,nxt
  assert len(seq)==36
  options=[]
  for rev in (False,True):
   a=np.asarray(seq[::-1]if rev else seq)
   for shift in range(36):
    b=np.roll(a,shift)
    if all(int(x)in adj[int(y)]for x,y in zip(b,order[k-1])):options.append((float(np.sum((Q[b]-Q[order[k-1]])**2)),rev,shift,b))
  assert options
  best=min(options,key=lambda x:x[0]);order[k]=best[3]
  assert all(len(adj[i]&set(order[k-1]))==2 for i in layer)
 rr=np.stack([order[k]for k in range(5)]);R=Q[rr];axes=np.asarray(cp[s]['axes']);center=np.asarray(cp[s]['center']);X=(R-center)@axes.T*1000
 e=np.roll(X[0],-1,axis=0)-X[0];length=np.linalg.norm(e,axis=1);cum=np.r_[0,np.cumsum(length[:-1])];total=length.sum();lr=cp[s]['canthi_ring_indices']
 arc=np.min(np.stack([np.minimum(abs(cum-cum[k]),total-abs(cum-cum[k]))for k in lr]),axis=0)
 # Freeze true local clamp near the original canthi, smooth transition based on measured material arc length.
 alpha=np.clip((arc-10.)/8.,0,1);weight=alpha*alpha*(3-2*alpha)
 upper=np.array(cp[s]['upper_ring_indices']);lower=np.array(cp[s]['lower_ring_indices']);r=X[0]
 yu=np.interp(r[:,0],r[upper,0],r[upper,1]);yl=np.interp(r[:,0],r[lower,0],r[lower,1]);meet=yl+.28*(yu-yl);dy=.92*weight*(meet-r[:,1]);dy[lr]=0
 newr=r[:,:2].copy();newr[:,1]+=dy
 # All native first4 paired loops. Skin declared semantically; this is not a fitted candidate.
 dist=dijkstra(graph,directed=False,indices=r0,min_only=True)
 counts={};rings={}
 for k in range(5):
  rings[str(k)]={'actual_native_row_count':len(order[k]),'geodesic_mm_min_p50_max':np.percentile(dist[order[k]],[0,50,100]).tolist(),
   'paired_previous_distance_mm_min_p50_max':np.percentile(np.linalg.norm((R[k]-R[k-1])*1000,axis=1),[0,50,100]).tolist()if k else None,
   'projected_xy_pair_prev_mm_min_p50_max':np.percentile(np.linalg.norm(X[k,:,:2]-X[k-1,:,:2],axis=1),[0,50,100]).tolist()if k else None,
   'paired_normal_offset_prev_mm_minmax':[float((X[k,:,2]-X[k-1,:,2]).min()),float((X[k,:,2]-X[k-1,:,2]).max())]if k else None}
 for k in range(4):
  ids0=set(order[k]);ids1=set(order[k+1]);n=sum(all(int(j)in ids0|ids1 for j in f)and any(int(j)in ids0 for j in f)and any(int(j)in ids1 for j in f)for f in G)
  counts[f'{k}-{k+1}']=n;assert n==72
 moving=set(rr[:4,weight>0].ravel().tolist());support|=moving
 rawrows={str(k):[int(np.flatnonzero(inv==i)[0])for i in order[k]]for k in order}
 rows[s]={'actual_nested_cycles':rings,'actual_adjacent_band_triangle_counts':counts,'actual_fixed_canthus_station_count':int((weight==0).sum()),'actual_transition_station_count':int(((weight>0)&(weight<1)).sum()),'max_target_rim_y_displacement_mm':float(np.abs(dy).max()),'old_chart_rim_area_mm2':area(r[:,:2]),'prospective_target_chart_rim_area_ratio':area(newr)/area(r[:,:2]),'actual_local_moving_possible_welded_rows':len(moving),'canthus_policy':'actual original rim geodesic along perimeter <=10mm frozen, smoothstep to full at18mm; outer ring4 always fixed'}
 private[s]={'skin_raw_paired_rows':rawrows,'skin_welded_paired_rows':rr.tolist(),'arc_weight':weight.tolist(),'rim_dy_mm':dy.tolist(),'arc_distance_to_canthus_mm':arc.tolist()}
# Existing old self witnesses and actual fringe new pairs all queried at planned immutable support.
refs=[1861,6671,6616,9933,10352,10392,10394,10395,10468]
scope={str(i):{'raw_vertices_in_possible_move':sum(int(x)in support for x in G[i]),'safely_fixed_all':all(int(x)not in support for x in G[i])}for i in refs}
out={'source_sha256':sha(P),'scope':'Actual real native 4×36 annular eye skin bands with paired topology, no new fit. This is a structural actuation contract; predicted chart opening is not rendered closure.','eyes':rows,'prior_failed_actual_face_control_scope':scope,'all_both_possible_moving_physical_rows':len(support)}
(D/'private-band.json').write_text(json.dumps(private,indent=2)+'\n');(D/'preflight.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
