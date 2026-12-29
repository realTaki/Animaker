"""Read exact original native CC0 source and true physical-lineage pose geometry, topology-only.
No candidate or strict label computation.
"""
from pathlib import Path
import os,json,time,hashlib,numpy as np
from posed_glb import PosedGLB
D=Path(__file__).resolve().parent
ROOT=Path(os.environ['ANIMAKE_SIROINO_SOURCE_ROOT']);PRIOR=Path(os.environ['ANIMAKE_PRIOR_E44_GEOMETRY_RECEIPT'])
FILES={'native':ROOT/'PC-original-copy.glb','lineage':ROOT/'PC-original-copy-lineage.npz','native_original':ROOT/'PC-source-private.npz','source_receipt':ROOT/'PC-source-receipt.json','prior_e44':PRIOR}
PINS={'native':'00bef6f5b2e095a557ebab89c50f56a558ca7c3236210f55f67135c081292029','lineage':'ca6a91e4466257cf8a20e65a37f6bdd0a6618a3ff28e360c7365c3926cde15c1','native_original':'0f3c04fd75dedd1685e6710afc5fcc9523c42528750325708332d44f1af488f3','source_receipt':'99cc4e1111918b4249ef69892eec88835f9c5720e44d719764045718d27167be','prior_e44':'d31de1860cd85c2892af9e26d7c09524de62ba2318f8d02056032485ef098b6e'}
STATES=[('D0',None,0.,False),('D906','Finger_L_curl',.90625,False),('D100','Finger_L_curl',1.,False),('F413','Finger_L_curl',.413,True),('F872','Finger_L_curl',.872,True),('C647','Combined_L',.647,True),('C1381','Combined_L',1.381,True)]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dig(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def dump(p,d):Path(p).write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
def adj(F,sel):
 incident=[[]for _ in range(F.max()+1)]
 for j,t in enumerate(F):
  for v in set(t):incident[v].append(j)
 z=set()
 for i in np.flatnonzero(sel):
  for v in F[i]:
   for j in incident[v]:
    if i!=j:z.add((min(int(i),j),max(int(i),j)))
 return z

def main():
 assert not(D/'qualification.json').exists();t0=time.monotonic();assert all(sha(FILES[k])==v for k,v in PINS.items());m=PosedGLB(FILES['native']);rest=m.parts();assert len(rest)==1 and rest[0].name=='PC-original-copy/0';raw=rest[0].points;F=rest[0].triangles;z=np.load(FILES['lineage']);ids=np.asarray(z['render_source_vertex'],int);u,first,iv=np.unique(ids,return_index=True,return_inverse=True);G=iv[F];original=np.load(FILES['native_original']);assert len(raw)==9807 and len(u)==8421 and len(F)==16704 and np.array_equal(u,np.arange(8421)) and np.array_equal(ids,iv) and np.array_equal(z['render_I'],F)and np.array_equal(z['physical_source_face'],np.arange(16704))and np.array_equal(z['physical_source_F'],G)and np.array_equal(original['F'],G);P=raw[first];assert np.array_equal(P[iv],raw)and np.array_equal(P[G],raw[F]);roi=np.all(P[G][:,:,0]>=.32,axis=1);vr=np.unique(G[roi]);assert int(roi.sum())==2039 and len(vr)==1058
 a,b=adj(F,roi),adj(G,roi);assert a<=b;extra=np.asarray(sorted(b-a),int).reshape(-1,2);cls=np.sum((G[extra[:,0],:,None]==G[extra[:,1],None,:]).any(2),axis=1);assert min(cls)>=1 and max(cls)<=3 and np.all(np.logical_not((F[extra[:,0],:,None]==F[extra[:,1],None,:]).any(axis=(1,2))));topo=D/'private/topology.npz';np.savez_compressed(topo,raw_F=F,physical_F=G,render_to_original=iv,roi=roi,source_extra_pairs=extra,shared_physical_count=cls)
 hist=json.loads(PRIOR.read_text());priorhash={r['sourceGeometrySHA256']for v in hist['clips'].values()for r in v['actualReferenceRows']};dev={None:hist['actualSourceDefaultRestContact'],.90625:hist['clips']['Finger_L_curl']['actualReferenceRows'][29],1.:hist['clips']['Finger_L_curl']['actualReferenceRows'][32]}
 assert m.clip_length('Finger_L_curl')==m.clip_length('Combined_L')==2.;rows=[]
 for k,clip,t,held in STATES:
  s=m.parts(clip=clip,time=t)if clip else m.parts();assert len(s)==1 and np.array_equal(s[0].triangles,F);Q=s[0].points;X=Q[first];dup=float(np.max(abs(Q-X[iv])));same=np.array_equal(Q,X[iv]) and np.array_equal(Q[F],X[G]);disp=np.linalg.norm(X[vr]-P[vr],axis=1)*1000;h=dig(X);out=D/'private/input'/f'{k}.npz';np.savez_compressed(out,raw_P=Q,physical_P=X);hh={'state':k,'actual_clip':clip,'actual_time_s':t,'fresh_held':held,'actual_raw_P_sha256':dig(Q),'actual_original_physical_P_sha256':h,'same_raw_physical_triangles_exact':same,'max_raw_duplicate_m':dup,'actual_roi_motion_max_mm':float(disp.max()),'actual_roi_fraction_ge1mm':float((disp>=1).mean()),'in_prior_e44_lattice_geometry_hashes':h in priorhash,'expected_development_geometry_sha256':dev[None if clip is None else t]['sourceGeometrySHA256']if not held else None,'private_geometry_sha256':sha(out)}
  if not held:hh.update({'historical_development_physical_strict_pair_count':dev[None if clip is None else t]['actualExactOriginalFacePairs'],'historical_development_physical_strict_pair_sha256':dev[None if clip is None else t]['actualPairIDsSHA256']})
  rows.append(hh);print(hh,flush=True)
 f=[r for r in rows if r['fresh_held']];g={'Q1_exact_source_lineage_face_identity_original_ROI':len(F)==16704 and len(vr)==1058,'Q2_any_raw_physical_duplicate_or_triangle_difference_absent':all(r['same_raw_physical_triangles_exact']and r['max_raw_duplicate_m']==0 for r in rows),'Q3_actual_fresh_native_geometry_and_motion':len(f)==4 and len(set(r['actual_original_physical_P_sha256']for r in f))==4 and all(not r['in_prior_e44_lattice_geometry_hashes']and r['actual_roi_motion_max_mm']>=2 and r['actual_roi_fraction_ge1mm']>=.1 for r in f),'Q4_actual_original_topology_delta_and_dev_geometry_identity':len(a)==10821 and len(b)==12551 and len(extra)==1730 and all(r['actual_original_physical_P_sha256']==r['expected_development_geometry_sha256']for r in rows if not r['fresh_held'])}
 o={'source_sha256':PINS,'source_original_F_sha256':dig(G),'source_render_F_sha256':dig(F),'source_original_ROI_sha256':dig(roi),'actual_native_raw_vertices':len(raw),'actual_true_source_physical_vertices':len(P),'actual_original_T':len(F),'actual_original_ROI_T':int(roi.sum()),'actual_original_ROI_physical_vertices':len(vr),'raw_topological_adjacency_count':len(a),'true_physical_topological_adjacency_count':len(b),'physical_only_adjacency_count':len(extra),'physical_only_class_counts':{str(j):int((cls==j).sum())for j in [1,2,3]},'physical_only_adjacency_pair_sha256':dig(extra),'private_topology_sha256':sha(topo),'states':rows,'gates':g,'qualified':all(g.values()),'fresh_or_development_new_broadphase_computed':False,'new_strict_labels_computed':False,'actual_source_acquisition_wall_s':time.monotonic()-t0};dump(D/'qualification.json',o);print(json.dumps(o,indent=2),flush=True)
if __name__=='__main__':main()
