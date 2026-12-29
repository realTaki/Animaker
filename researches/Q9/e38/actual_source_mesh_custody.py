"""Exact existing FBX raw source topology map and per-row weight qualification."""
from pathlib import Path
import json,numpy as np
from mapped_motion import Source,D,SHA
s=Source();p=Path('${ANIMAKE_PRIOR_STOCKING_STUDY}/private/source-rawmap.npz');old=np.load(p);out={}
for n,i,q,J,W in s.actual_owners():
 at=q['attributes'];P=s.g.array(at['POSITION']);N=s.g.array(at['NORMAL']);F=s.g.triangles(n,q);base=n.rsplit('/',1)[0];m=old[base+'_raw'];idx=old[base+'_split_faces'];assert np.array_equal(F,idx);_,ix,inv=np.unique(m,return_index=True,return_inverse=True);Wfull=np.zeros((len(P),len(s.joints)))
 for k in range(W.shape[1]):np.add.at(Wfull,(np.arange(len(P)),J[:,k]),W[:,k])
 duplicate_positive=sum(len(set(j[w>0]))!=int((w>0).sum())for j,w in zip(J,W));pdup=float(np.max(np.linalg.norm(P-P[ix[inv]],axis=1)));wdup=float(abs(Wfull-Wfull[ix[inv]]).max());normdev=float(abs(np.linalg.norm(N,axis=1)-1).max());counts=(W>0).sum(1);r=counts>4
 # Original native rendering row P/N/UV and skin source map remain exact. N can differ at legitimate shading splits.
 out[n]={'actual_original_native_raw_V':len(P),'actual_source_physical_vertices':len(ix),'actual_source_original_T':len(F),'original_face_index_exact':True,'source_actual_nonnegative_weights':bool((W>=0).all()),'source_positive_duplicate_joint_rows':int(duplicate_positive),'source_physical_duplicate_position_max_mm':pdup*1000,'source_physical_duplicate_weight_max':wdup,'source_stored_normal_max_unit_deviation':normdev,'source_actual_5plus_weight_rows':int(r.sum()),'actual_selected_original_faces':int(r[F].any(1).sum()),'source_normals_finite':bool(np.isfinite(N).all()),'source_positions_finite':bool(np.isfinite(P).all())}
r={'exact_original_source_rawmap_sha256':SHA(p),'source_provenance':'Exact Q9/e27 private original FBX source raw vertex/face correspondence, no approximate coordinate-matching or source geometry copy in fit. Source original FBX geometry/skin/normal remains fixed.', 'source_owner_custody':out}
(D/'actual-source-mesh-custody.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r,indent=2))
