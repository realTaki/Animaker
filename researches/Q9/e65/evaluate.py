"""Canonical raw/true source index domain audit; independently verify all removed pair strict labels."""
from pathlib import Path
import json,hashlib,time,numpy as np
import strict_crossing_gate as canon
D=Path(__file__).resolve().parent;C_SHA='21ffac1bfb38eb94ba8c066911c193da1b5b05a8484c00a01f5659f9583031e8';EPS=1e-5

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dig(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def dump(p,z):Path(p).write_text(json.dumps(z,indent=2,allow_nan=False)+'\n')
def timed(fn):
 w=time.perf_counter();c=time.process_time();z=fn();return z,{'cpu_s':time.process_time()-c,'wall_s':time.perf_counter()-w}
def key(p):return (p[:,0].astype(np.int64)<<32)|p[:,1].astype(np.int64)
def mask_exact(tri,p):
 A=tri[p[:,0]];B=tri[p[:,1]];return canon.penetrating(A,B)|canon.penetrating(B,A)
def inner(a,b):return np.einsum('ij,ij->i',a,b)

def plane_hits(A,B):
 # Independent plane intersection then Gram barycentric. Same explicit source exact software threshold; no Möller h/q computation.
 e1=B[:,1]-B[:,0];e2=B[:,2]-B[:,0];n=np.cross(e1,e2);nn=inner(n,n);aa=inner(e1,e1);bb=inner(e1,e2);cc=inner(e2,e2);out=[]
 for i in range(3):
  o=A[:,i];ray=A[:,(i+1)%3]-o;den=inner(ray,n);scale=np.linalg.norm(ray,axis=1)*np.linalg.norm(e1,axis=1)*np.linalg.norm(e2,axis=1);valid=(scale>0)&(np.abs(den)>scale*1e-9)&(nn>0);t=np.divide(inner(B[:,0]-o,n),den,out=np.zeros_like(den),where=valid);pt=o+t[:,None]*ray;dx=pt-B[:,0];du=inner(dx,e1);dv=inner(dx,e2);u=np.divide(cc*du-bb*dv,nn,out=np.zeros_like(den),where=valid);v=np.divide(aa*dv-bb*du,nn,out=np.zeros_like(den),where=valid);hit=valid&(t>EPS)&(t<1-EPS)&(u>EPS)&(v>EPS)&(u+v<1-EPS);plane_residual=np.divide(abs(inner(dx,n)),np.sqrt(nn),out=np.zeros_like(den),where=nn>0);out.append({'edge':i,'hit':hit,'t':t,'u':u,'v':v,'point':pt,'plane_residual_m':plane_residual})
 return out

def independent_check(T,G,P,pairs,cls):
 A=T[pairs[:,0]];B=T[pairs[:,1]];ds=[plane_hits(A,B),plane_hits(B,A)];hit=np.logical_or.reduce([x['hit']for d in ds for x in d]);w=[]
 for j in np.flatnonzero(hit):
  i0,i1=pairs[j];shared=np.intersect1d(G[i0],G[i1]);assert len(shared)==cls[j];pts=P[shared];hits=[]
  for dr,d in enumerate(ds):
   for h in d:
    if not h['hit'][j]:continue
    p=h['point'][j];dist=float(np.linalg.norm(pts-p,axis=1).min());edged=[]
    if len(pts)>1:
     for a in range(len(pts)):
      for b in range(a+1,len(pts)):
       aa,bb=pts[a],pts[b];e=bb-aa;l=e@e;s=float(np.clip((p-aa)@e/l,0.,1.))if l>0 else 0.;edged.append(float(np.linalg.norm(p-aa-s*e)))
    u=float(h['u'][j]);v=float(h['v'][j]);t=float(h['t'][j]);margin=min(u-EPS,v-EPS,1-EPS-u-v,t-EPS,1-EPS-t);hits.append({'direction':dr,'edge_index':h['edge'],'actual_world_point_m':p.tolist(),'t':t,'u':u,'v':v,'strict_param_margin':margin,'actual_plane_residual_m':float(h['plane_residual_m'][j]),'distance_to_shared_physical_vertex_mm':1000*dist,'distance_to_shared_physical_edge_mm':1000*min(edged)if edged else None})
  assert hits;w.append({'pair_original_face_ids':pairs[j].tolist(),'shared_physical_vertex_ids':shared.tolist(),'shared_physical_vertex_count':int(cls[j]),'independent_hits':hits})
 return hit,w

def stcount(s):return {'count':len(s),'sha256':dig(s)}
def unique_union(ls):return np.unique(np.vstack(ls),axis=0)if ls else np.empty((0,2),int)

def main():
 start=time.monotonic();assert not(D/'result-private.json').exists() and sha(canon.__file__)==C_SHA;q=json.loads((D/'qualification.json').read_text());assert q['qualified']and not q['new_strict_labels_computed']and not q['fresh_or_development_new_broadphase_computed'];tp=D/'private/topology.npz';assert sha(tp)==q['private_topology_sha256'];z=np.load(tp);F,G,iv,roi,extra,expected_cls=[z[k]for k in ['raw_F','physical_F','render_to_original','roi','source_extra_pairs','shared_physical_count']];assert dig(F)==q['source_render_F_sha256']and dig(G)==q['source_original_F_sha256']and dig(extra)==q['physical_only_adjacency_pair_sha256'];expected_key=key(extra);refs={};rows=[];arrs={};witnesses={}
 for s in q['states']:
  state=s['state'];p=D/'private/input'/f'{state}.npz';assert sha(p)==s['private_geometry_sha256'];x=np.load(p);Q,P=x['raw_P'],x['physical_P'];assert dig(Q)==s['actual_raw_P_sha256']and dig(P)==s['actual_original_physical_P_sha256']and np.array_equal(Q,P[iv])and np.array_equal(Q[F],P[G]);T=Q[F]
  a,ta=timed(lambda:canon.candidates(Q,F,roi));b,tb=timed(lambda:canon.candidates(P,G,roi));ka,kb=key(a),key(b);assert np.array_equal(a,np.unique(a,axis=0))and np.array_equal(b,np.unique(b,axis=0));subset=bool(np.isin(kb,ka).all());rem=a[~np.isin(ka,kb)];delta_exact=subset and np.array_equal(rem,extra);cr=(G[rem[:,0],:,None]==G[rem[:,1],None,:]).any(2).sum(1);rawshare=(F[rem[:,0],:,None]==F[rem[:,1],None,:]).any(2).sum(1);cls_valid=bool(np.all((cr>=1)&(cr<=3))and not rawshare.any())
  ay,tsa=timed(lambda:mask_exact(T,a));by,tsb=timed(lambda:mask_exact(P[G],b));stricta=a[ay];strictb=b[by];rr=mask_exact(T,rem);positive=rem[rr];raw_rem=bool(np.array_equal(positive,stricta[np.isin(key(stricta),key(rem))]));decomp=subset and raw_rem and np.array_equal(strictb,stricta[~np.isin(key(stricta),key(rem))]);(iy,w),ti=timed(lambda:independent_check(T,G,P,rem,cr));parity=np.array_equal(iy,rr);genuine=all(all(h['strict_param_margin']>0 and h['actual_plane_residual_m']<=1e-8 and np.all(np.isfinite(h['actual_world_point_m']))for h in z['independent_hits'])for z in w)
  hint={'by_shared_physical_vertex_count':{str(j):{'removed_candidates':int((cr==j).sum()),'canonical_raw_strict_positive':int(((cr==j)&rr).sum()),'independent_strict_positive':int(((cr==j)&iy).sum())}for j in [1,2,3]},'canonical_raw_removed_positive_pairs':len(positive),'independent_removed_positive_pairs':int(iy.sum()),'independent_boolean_mismatch_count':int((iy!=rr).sum()),'independent_verified_witness_positive_pair_count':len(w),'actual_witness_intersection_count':sum(len(x['independent_hits'])for x in w),'witness_finite_strict_param_and_plane_guard':genuine}
  if w:
   h=[x for y in w for x in y['independent_hits']];dd=[x['distance_to_shared_physical_vertex_mm']for x in h];ee=[x['distance_to_shared_physical_edge_mm']for x in h if x['distance_to_shared_physical_edge_mm']is not None];hint.update({'actual_witness_shared_vertex_distance_mm_min_median_max':[float(min(dd)),float(np.median(dd)),float(max(dd))],'actual_witness_shared_edge_distance_mm_min_median_max':[float(min(ee)),float(np.median(ee)),float(max(ee))]if ee else None,'actual_witness_min_strict_param_margin':float(min(x['strict_param_margin']for x in h)),'actual_witness_max_plane_residual_m':float(max(x['actual_plane_residual_m']for x in h))})
  dev_ok=True if s['fresh_held']else (len(strictb)==s['historical_development_physical_strict_pair_count']and dig(strictb)==s['historical_development_physical_strict_pair_sha256'])
  row={'state':state,'fresh_held':s['fresh_held'],'actual_clip':s['actual_clip'],'actual_time_s':s['actual_time_s'],'raw_A_candidates':stcount(a),'physical_B_candidates':stcount(b),'removed_exact_candidate_difference':stcount(rem),'raw_A_strict':stcount(stricta),'physical_B_strict':stcount(strictb),'raw_strict_in_removed_physical_adjacency':stcount(positive),'removed_classification':hint,'actual_B_candidate_subset':subset,'exact_topology_candidate_difference_verified':delta_exact,'removed_exact_source_classification_verified':cls_valid,'actual_strict_retained_set_decomposition_verified':decomp,'actual_historical_development_B_strict_ID_parity':dev_ok,'independent_removed_label_parity':parity,'A_B_timing_descriptive':{'A_broadphase':ta,'B_broadphase':tb,'A_strict':tsa,'B_strict':tsb,'independent_removed':ti}};rows.append(row);refs[state]={'A':stricta,'B':strictb,'removed':positive};arrs.update({f'{state}_A_candidates':a,f'{state}_B_candidates':b,f'{state}_removed_candidates':rem,f'{state}_A_strict':stricta,f'{state}_B_strict':strictb,f'{state}_removed_raw_strict':positive,f'{state}_removed_classes':cr,f'{state}_removed_original_strict_bool':rr,f'{state}_removed_independent_strict_bool':iy});witnesses[state]=w;print(state,json.dumps(row),flush=True)
 # Report fresh per-state novel source contact IDs and unique removal identity union separately; no temporal scheduling.
 for r in rows:
  k=r['state'];o={}
  for a in ['A','B']:
   x=refs[k][a];new=x[~np.isin(key(x),key(refs['D0'][a]))];arrs[f'{k}_{a}_source_rest_novel_strict']=new;o[a]=stcount(new)
  r['actual_novel_strict_vs_own_D0']=o
 def aggregate(selection):
  rr=[r for r in rows if r['fresh_held']==selection];out={'states':len(rr),'raw_candidate_occurrences':sum(r['raw_A_candidates']['count']for r in rr),'physical_candidate_occurrences':sum(r['physical_B_candidates']['count']for r in rr),'raw_strict_occurrences':sum(r['raw_A_strict']['count']for r in rr),'physical_strict_occurrences':sum(r['physical_B_strict']['count']for r in rr),'removed_candidate_occurrences':sum(r['removed_exact_candidate_difference']['count']for r in rr),'removed_raw_strict_occurrences':sum(r['raw_strict_in_removed_physical_adjacency']['count']for r in rr),'unique_removed_raw_strict_pair_ids':len(unique_union([refs[r['state']]['removed']for r in rr])),'unique_raw_novel_vs_D0':len(unique_union([arrs[f'{r["state"]}_A_source_rest_novel_strict']for r in rr])),'unique_physical_novel_vs_D0':len(unique_union([arrs[f'{r["state"]}_B_source_rest_novel_strict']for r in rr])),'removed_classes':{str(j):{k:sum(r['removed_classification']['by_shared_physical_vertex_count'][str(j)][k]for r in rr)for k in ['removed_candidates','canonical_raw_strict_positive','independent_strict_positive']}for j in [1,2,3]}};return out
 fresh,dev=aggregate(True),aggregate(False);g={'G1_actual_source_and_identical_face_triangle_coordinates':True,'G2_all_candidate_exact_topology_delta_and_classes':all(r['exact_topology_candidate_difference_verified']and r['removed_exact_source_classification_verified']for r in rows),'G3_all_strict_retained_decomposition_and_development_identity':all(r['actual_strict_retained_set_decomposition_verified']and r['actual_historical_development_B_strict_ID_parity']for r in rows),'G4_fresh_native_positive_and_novel':all(r['physical_B_strict']['count']>0 for r in rows if r['fresh_held']) and fresh['unique_physical_novel_vs_D0']>=1,'G5_all_removed_independent_labels_and_positive_witness_guard':all(r['independent_removed_label_parity']and r['removed_classification']['witness_finite_strict_param_and_plane_guard']for r in rows)}
 np.savez_compressed(D/'private/exact-identities.npz',**arrs);dump(D/'private/actual-witnesses.json',witnesses);o={'scope':'Original actual CC0 native identical triangles; separate raw index and source-proven physical adjacency exclusion. No geometry mutation or production safety claim.','qualification_sha256':sha(D/'qualification.json'),'prospective_lock_sha256':sha(D/'prospective-lock.sha256'),'states':rows,'development_only':dev,'fresh_held':fresh,'gates':g,'audit_complete_pass':all(g.values()),'private_exact_identity_sha256':sha(D/'private/exact-identities.npz'),'private_actual_witnesses_sha256':sha(D/'private/actual-witnesses.json'),'actual_audit_wall_s':time.monotonic()-start};dump(D/'result-private.json',o);print(json.dumps(o,indent=2),flush=True)
if __name__=='__main__':main()
