"""Approved source-only largest actual true connected lower outsole; original broad source unchanged."""
from pathlib import Path
import json,hashlib,sys
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
D=Path(__file__).resolve().parent;C=Path('${ANIMAKE_HISTORICAL_REPO_ROOT}');sys.path.insert(0,str(C/'base/qa'))
from posed_glb import PosedGLB
m=PosedGLB(C/'dist/pilot/anime-pilot-quad.glb');z=np.load(D/'private-sole-domain.npz');P=m.parts(only=['Legs/0'])[0].points[z['first']];I=z['I'];out={k:z[k]for k in ['I','first','ix']};rows=[]
for side in 'lr':
 fids=np.flatnonzero(z[side+'_sole_face_mask']);F=I[fids];u,mp=np.unique(F,return_inverse=True);ff=mp.reshape(-1,3);E=np.vstack([ff[:,[0,1]],ff[:,[1,2]],ff[:,[2,0]]]);M=coo_matrix((np.ones(len(E)),(E[:,0],E[:,1])),shape=(len(u),len(u))).tocsr();num,lab=connected_components(M,directed=False)
 cs=[]
 for k in range(num):
  ids=u[lab==k];t=np.isin(F,ids).all(1);q=P[ids];cs.append((len(ids),k,ids,fids[t],{'material_physical_V':len(ids),'original_native_T':int(t.sum()),'source_bind_bbox_m':[q.min(0).tolist(),q.max(0).tolist()]}))
 cs.sort(key=lambda x:(-x[0],x[1]));n,_,v,f,r=cs[0];assert n==239 and len(f)==412 and len(cs)==3
 mask=np.zeros(len(I),bool);mask[f]=True;p=P[v];out[side+'_sole_weld_ids']=v;out[side+'_sole_face_mask']=mask;out[side+'_heel_weld_ids']=v[p[:,2]<0];out[side+'_toe_weld_ids']=v[p[:,2]>=.04]
 rows.append({'side':side,'actual_original_broad_source_components':[x[-1]for x in cs],'approved_primary_outsole':r,'original_native_heel_region_V':int((p[:,2]<0).sum()),'original_native_toe_region_V':int((p[:,2]>=.04).sum()),'removed_disconnected_raised_toe_underside_components':2})
np.savez_compressed(D/'private-sole-domain-corrected.npz',**out);rec={'scope':'Approved source-only correction after actual source visual: retain largest connected true full lower outsole spanning heel/toe, remove two disconnected higher small toe-decoration undersides. Same exact original I/physical source positions, source original broad record preserved, no candidate or held.','source_previous_broad_domain_SHA256':hashlib.sha256((D/'private-sole-domain.npz').read_bytes()).hexdigest(),'corrected_domain_SHA256':hashlib.sha256((D/'private-sole-domain-corrected.npz').read_bytes()).hexdigest(),'rows':rows}
(D/'source-sole-corrected.json').write_text(json.dumps(rec,indent=2)+'\n');print(json.dumps(rec,indent=2))
