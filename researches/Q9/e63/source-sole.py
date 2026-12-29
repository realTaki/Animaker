"""Actual original source bind sole topology qualification; no clip results or candidate."""
from pathlib import Path
import json,sys,hashlib
import numpy as np
D=Path(__file__).resolve().parent;C=Path('${ANIMAKE_HISTORICAL_REPO_ROOT}');sys.path.insert(0,str(C/'base/qa'))
from posed_glb import PosedGLB
S=C/'dist/pilot/anime-pilot-quad.glb';sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();assert sha(S)=='debe36af559354a29572f48dccbe0bfddf70018e7152dc8594b22494dd884ede';m=PosedGLB(S)
n,k,owner,p=next(x for x in m.surfaces()if x[2]=='Legs/0');at=p['attributes'];skin=m.doc['skins'][m.nodes[n]['skin']];J=m.array(at['JOINTS_0']).astype(int);W=m.array(at['WEIGHTS_0']);names={x['name']:i for i,x in enumerate(m.nodes)if 'name'in x};part=m.parts(only=[owner])[0];P=part.points;F=part.triangles;raw=m.array(at['POSITION'])
# Preserve actual source exact physical weld only when true P and complete normalized W match.
D0=np.zeros((len(P),len(skin['joints'])))
for k in range(J.shape[1]):np.add.at(D0,(np.arange(len(P)),J[:,k]),W[:,k])
D0/=D0.sum(1,keepdims=True);_,first,ix=np.unique(raw,axis=0,return_index=True,return_inverse=True);assert np.array_equal(D0,D0[first[ix]])and np.array_equal(P,P[first[ix]])
Q=P[F];N=np.cross(Q[:,1]-Q[:,0],Q[:,2]-Q[:,0]);area=np.linalg.norm(N,axis=1);N/=np.maximum(area[:,None],1e-30)
# Native source known named anatomical Foot + Ball + Ball_leaf weights.
# True downward-facing material triangles in lower boot region; exact original geometry,
# not minimum joint height or source pose-selected points. Toe/heel support both present.
out={'I':ix[F],'first':first,'ix':ix};rows=[]
for side in 'lr':
 nodes=[names[f'{a}_{side}']for a in ['foot','ball','ball_leaf']];j=np.asarray(skin['joints']);ww=np.sum(D0[:,np.isin(j,nodes)],axis=1)
 face=(ww[F].mean(1)>.5)&(N[:,1]<-.5)&(Q.mean(1)[:,1]<.06)
 v=np.unique(ix[F[face]]);p0=P[first[v]];assert len(v)>100
 out[side+'_sole_weld_ids']=v;out[side+'_sole_face_mask']=face
 heel=v[p0[:,2]<.0];toe=v[p0[:,2]>=.04]
 out[side+'_heel_weld_ids']=heel;out[side+'_toe_weld_ids']=toe
 rows.append({'side':side,'source_joint_nodes':nodes,'true_downward_native_source_faces':int(face.sum()),'source_exact_welded_material_vertices':len(v),'source_heel_region_welded_vertices':len(heel),'source_toe_region_welded_vertices':len(toe),'source_actual_bind_world_bbox_m':[p0.min(0).tolist(),p0.max(0).tolist()],'source_original_downward_face_area_m2':float(area[face].sum()/2),'actual_bind_lowest_original_vertex_mm':float(p0[:,1].min()*1000)})
np.savez_compressed(D/'private-sole-domain.npz',**out)
rec={'source_SHA256':sha(S),'scope':'Actual native original source bind boot downward physical material surface selected solely by actual named Foot/Ball source weights + source downward face orientation and lower boot native y. No arbitrary primitive, no source pose fitting. True actual original source heel/toe separated material bands, not a floor guarantee.','native_source_owner':owner,'original_raw_V':len(P),'original_exact_deformation_compatible_weld_V':len(first),'original_T':len(F),'all_source_exact_duplicate_W_equal':True,'all_source_exact_duplicate_bind_world_equal':True,'sole_roster':rows,'private_domain_SHA256':sha(D/'private-sole-domain.npz')}
(D/'source-sole-qualification.json').write_text(json.dumps(rec,indent=2)+'\n');print(json.dumps(rec,indent=2))
