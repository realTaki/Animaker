"""Actual source-only body-derived native stocking band correspondence, evaluator-only true garment map."""
import numpy as np,collections,json
from pathlib import Path
from scipy.spatial import cKDTree
D=Path(__file__).resolve().parent;BASE=Path('${ANIMAKE_PRIOR_GARMENT_STUDY}')
a=np.load(BASE/'private-native-source.npz');P=a['SiroinoSotai_PC_P'];Q=a['Socks_P'];F=a['SiroinoSotai_PC_F'];G=a['Socks_F'];B=(P[:,0]>0)&(P[:,1]>.282)&(P[:,1]<.572);S=(Q[:,0]>0)&(Q[:,1]>.282)&(Q[:,1]<.572)
bi=np.flatnonzero(B);si=np.flatnonzero(S);dis,idx=cKDTree(P).query(Q[si]);assert len(bi)==len(si)==len(np.unique(idx))==466 and np.array_equal(np.sort(idx),bi)
mp=np.full(len(Q),-1);mp[si]=idx;reverse=np.full(len(P),-1);reverse[idx]=si;bt=np.flatnonzero(B[F].all(1));st=np.flatnonzero(S[G].all(1));fe={tuple(sorted(t)):int(i)for i,t in zip(bt,F[bt])};ge={tuple(sorted(t)):int(i)for i,t in zip(st,mp[G[st]])};assert set(fe)==set(ge)and len(fe)==897
# Require matching directed physical triangle orientation, not merely unordered IDs.
def same(a,b):return any(np.array_equal(a,np.roll(b,j))for j in range(3))
pairs=np.array([[fe[k],ge[k]]for k in sorted(fe)]);orient=sum(same(F[i],mp[G[j]])for i,j in pairs)
E=collections.Counter(tuple(sorted((int(i),int(j))))for t in F[bt]for i,j in zip(t,np.roll(t,-1)));bd=[e for e,n in E.items()if n==1];Adj=collections.defaultdict(set)
for i,j in bd:Adj[i].add(j);Adj[j].add(i)
todo=set(Adj);rim=[]
while todo:
 k=todo.pop();q={k};s=[k]
 while s:
  q0=s.pop()
  for m in Adj[q0]:
   if m not in q:q.add(m);s.append(m);todo.discard(m)
 rim.append({'V':len(q),'closed_cycle':all(len(Adj[i])==2 for i in q),'known_body_mean_y_mm':float(P[list(q),1].mean()*1000),'body_y_span_mm':float(np.ptp(P[list(q),1])*1000)})
N=a['SiroinoSotai_PC_N'];n=np.zeros_like(P);g=np.zeros_like(P);tri=np.cross(P[F[:,1]]-P[F[:,0]],P[F[:,2]]-P[F[:,0]])
for j in range(3):np.add.at(n,F[:,j],N[:,j]);np.add.at(g,F[:,j],tri)
n/=np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1e-15);g/=np.maximum(np.linalg.norm(g,axis=1,keepdims=True),1e-15)
true=Q[si]-P[idx];off_g=np.linalg.norm(Q[si]-(P[idx]+.001*g[idx]),axis=1)*1000;off_n=np.linalg.norm(Q[si]-(P[idx]+.001*n[idx]),axis=1)*1000
W0=np.zeros((len(P),len(a['bones'])));W1=np.zeros((len(Q),len(a['bones'])));np.put_along_axis(W0,a['SiroinoSotai_PC_J'],a['SiroinoSotai_PC_W'],axis=1);np.put_along_axis(W1,a['Socks_J'],a['Socks_W'],axis=1);e=np.abs(W0[idx]-W1[si]).sum(1)
rep={'known_body_band_m':[.282,.572],'known_body_V':len(bi),'actual_source_sock_V':len(si),'nearest_evaluator_correspondence_unique':len(np.unique(idx)),'actual_body_band_T':len(bt),'actual_source_band_T':len(st),'matching_undirected_T':len(pairs),'matching_directed_T':int(orient),'body_boundary_loops':rim,'body_boundary_edge_count':len(bd),'body_patch_Euler':int(len(bi)-len(E)+len(bt)),'actual_true_garment_minus_body_dist_mm_min_med_max':np.percentile(dis*1000,[0,50,100]).tolist(),'evaluator_only_actual_fixed_1mm_body_authored_normal_residual_mm':np.percentile(off_n,[0,50,95,100]).tolist(),'evaluator_only_actual_fixed_1mm_body_geometric_normal_residual_mm':np.percentile(off_g,[0,50,95,100]).tolist(),'source_weight_l1_matched_rows':{'exact_1e-6':int((e<1e-6).sum()),'median':float(np.median(e)),'max':float(e.max())},'source_original_sock_actual_upper_opening_20V_above_band':True,'scope':'Body subset picked by known body-side region. Correspondence and direct 1mm residual computed only for source diagnosis, not candidate construction or hidden source P fit. Body-derived patch would use actual known body topology/normals/skin; native garment target map stays with evaluator, except exact conditioned boundary if approved.'}
(D/'native-band-correspondence.json').write_text(json.dumps(rep,indent=2)+'\n');np.savez_compressed(D/'private-evaluator-band-map.npz',body_ids=bi,sock_ids=reverse[bi],body_face_ids=pairs[:,0],sock_face_ids=pairs[:,1],rim_body_ids=np.unique(bd))
print(json.dumps(rep,indent=2))
