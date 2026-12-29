"""Independent exact identity/strict readback and direct linear-system witness verification; no new candidates.
"""
from pathlib import Path
import hashlib,json,numpy as np
from strict_crossing_gate import penetrating
D=Path(__file__).resolve().parent;q=json.loads((D/'qualification.json').read_text());r=json.loads((D/'result-private.json').read_text());z=np.load(D/'private/topology.npz');x=np.load(D/'private/exact-identities.npz');w=json.loads((D/'private/actual-witnesses.json').read_text());n=0

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dig(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def eq(a,b):
 global n
 if isinstance(a,str):assert a==b
 else:assert np.allclose(a,b,rtol=0,atol=1e-10)
 n+=1

def runmask(T,p):
 a=T[p[:,0]];b=T[p[:,1]];return penetrating(a,b)|penetrating(b,a)
def tuple_set(a):return set(map(tuple,a))
def independent_linear(A,B):
 hit=np.zeros(len(A),bool)
 for X,Y in [(A,B),(B,A)]:
  u=Y[:,1]-Y[:,0];v=Y[:,2]-Y[:,0]
  for i in range(3):
   o=X[:,i];ray=X[:,(i+1)%3]-o;M=np.stack([ray,-u,-v],axis=2);det=np.linalg.det(M);scale=np.linalg.norm(ray,axis=1)*np.linalg.norm(u,axis=1)*np.linalg.norm(v,axis=1);eligible=(scale>0)&(abs(det)>scale*1e-9);sol=np.linalg.solve(M[eligible],(Y[:,0]-o)[eligible,:,None])[...,0];t,uu,vv=sol.T;out=(t>1e-5)&(t<1-1e-5)&(uu>1e-5)&(vv>1e-5)&(uu+vv<1-1e-5);mask=np.zeros(len(A),bool);mask[eligible]=out;hit|=mask
 return hit

eq(sha(D/'qualification.json'),r['qualification_sha256']);eq(sha(D/'private/topology.npz'),q['private_topology_sha256']);eq(sha(D/'private/exact-identities.npz'),r['private_exact_identity_sha256']);eq(sha(D/'private/actual-witnesses.json'),r['private_actual_witnesses_sha256']);F,G,iv,roi,extra=[z[k]for k in ['raw_F','physical_F','render_to_original','roi','source_extra_pairs']];cnt=0;full=0;positive=0;witness_residual=[]
for row,qual in zip(r['states'],q['states']):
 k=row['state'];eq(k,qual['state']);p=D/'private/input'/f'{k}.npz';eq(sha(p),qual['private_geometry_sha256']);v=np.load(p);P,Q=v['physical_P'],v['raw_P'];eq(np.array_equal(Q,P[iv]),True);eq(np.array_equal(Q[F],P[G]),True);T=Q[F];a=x[f'{k}_A_candidates'];b=x[f'{k}_B_candidates'];e=x[f'{k}_removed_candidates'];sa=x[f'{k}_A_strict'];sb=x[f'{k}_B_strict'];sr=x[f'{k}_removed_raw_strict'];cc=x[f'{k}_removed_classes'];lbl=x[f'{k}_removed_original_strict_bool'];ind=x[f'{k}_removed_independent_strict_bool'];eq(dig(e),dig(extra));assert tuple_set(a)-tuple_set(b)==tuple_set(extra) and tuple_set(b)<=tuple_set(a);n+=2
 for p0,f0 in [(a,'raw_A_candidates'),(b,'physical_B_candidates'),(e,'removed_exact_candidate_difference'),(sa,'raw_A_strict'),(sb,'physical_B_strict'),(sr,'raw_strict_in_removed_physical_adjacency')]:eq(dig(p0),row[f0]['sha256']);eq(len(p0),row[f0]['count'])
 # Existing exact candidate arrays; no broadphase generated a second time.
 eq(dig(a[runmask(T,a)]),dig(sa));eq(dig(b[runmask(T,b)]),dig(sb));eq(dig(e[runmask(T,e)]),dig(sr));full+=len(a)+len(b)
 cs=np.array([len(set(G[i])&set(G[j]))for i,j in e]);eq(cs,cc);eq(np.all([not(set(F[i])&set(F[j]))for i,j in e]),True)
 for j in [1,2,3]:
  a0=row['removed_classification']['by_shared_physical_vertex_count'][str(j)];eq(int((cs==j).sum()),a0['removed_candidates']);eq(int((lbl&(cs==j)).sum()),a0['canonical_raw_strict_positive'])
 check=independent_linear(T[e[:,0]],T[e[:,1]]);eq(check,lbl);eq(check,ind);cnt+=len(check);positive+=int(check.sum())
 for rec in w[k]:
  i,j=rec['pair_original_face_ids'];shared=np.intersect1d(G[i],G[j]);eq(shared,rec['shared_physical_vertex_ids']);assert tuple([i,j])in tuple_set(sr);n+=1
  for h in rec['independent_hits']:
   A,B=(T[i],T[j])if h['direction']==0 else(T[j],T[i]);o=A[h['edge_index']];ray=A[(h['edge_index']+1)%3]-o;u=B[1]-B[0];v=B[2]-B[0];sol=np.linalg.solve(np.column_stack([ray,-u,-v]),B[0]-o);eq(sol,[h['t'],h['u'],h['v']]);X=o+sol[0]*ray;Y=B[0]+sol[1]*u+sol[2]*v;dist=float(np.linalg.norm(X-Y));assert dist<1e-8;n+=1;eq(X,h['actual_world_point_m']);eq(float(min(np.linalg.norm(P[shared]-X,axis=1))*1000),h['distance_to_shared_physical_vertex_mm']);witness_residual.append(dist)
 for a,p0 in [('A',sa),('B',sb)]:
  rest=tuple_set(x[f'D0_{a}_strict']);nov=np.asarray([v for v in p0 if tuple(v)not in rest],dtype=p0.dtype).reshape(-1,2);eq(dig(nov),row['actual_novel_strict_vs_own_D0'][a]['sha256']);eq(len(nov),row['actual_novel_strict_vs_own_D0'][a]['count'])
for fresh in [False,True]:
 rows=[s for s in r['states']if s['fresh_held']==fresh];a=r['fresh_held'if fresh else'development_only'];
 for field,key in [('raw_A_candidates','raw_candidate_occurrences'),('physical_B_candidates','physical_candidate_occurrences'),('raw_A_strict','raw_strict_occurrences'),('physical_B_strict','physical_strict_occurrences'),('removed_exact_candidate_difference','removed_candidate_occurrences'),('raw_strict_in_removed_physical_adjacency','removed_raw_strict_occurrences')]:eq(sum(s[field]['count']for s in rows),a[key])
 for domain,kk in [('A','unique_raw_novel_vs_D0'),('B','unique_physical_novel_vs_D0')]:eq(len(set().union(*(tuple_set(x[f'{s["state"]}_{domain}_source_rest_novel_strict'])for s in rows))),a[kk])
o={'all_pass':True,'checks':n,'actual_removed_pair_occurrences_independent_linear_system_check':cnt,'actual_raw_and_physical_saved_full_candidate_predicate_checks':full,'actual_removed_strict_positive_occurrences':positive,'actual_independently_solved_witness_intersection_count':len(witness_residual),'max_independent_witness_segment_plane_agreement_m':max(witness_residual)if witness_residual else None,'result_sha256':sha(D/'result-private.json'),'exact_identity_sha256':sha(D/'private/exact-identities.npz'),'actual_witness_sha256':sha(D/'private/actual-witnesses.json'),'scope':'Independent static actual array/aggregate and alternate 3x3 linear intersection solver on ALL removed source pairs; no new broadphase or geometry candidate.','gates':r['gates']};(D/'independent-aggregate.json').write_text(json.dumps(o,indent=2)+'\n');print(json.dumps(o,indent=2))
