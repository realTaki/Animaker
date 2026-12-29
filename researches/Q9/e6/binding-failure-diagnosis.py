"""Post-seal explanatory observation of existing native facet209, no candidate fit."""
from pathlib import Path
import json,numpy as np
from geometry import bind_rest, frame
D=Path(__file__).resolve().parent;a=np.load(D/'private/fit-input.npz');P=a['body_P'];F=a['body_F'];G=a['garment_P'];GF=a['garment_F'];i,b,o,d=bind_rest(P,F,G);truth=np.load(D/'private/source-garment-keys.npz')['keys'];B=np.load(D/'private/B-keys.npz')['keys'];f=GF[209]
def area(p):return float(np.linalg.norm(np.cross(p[1]-p[0],p[2]-p[0]))*5e5)
N=frame(P[F[i[f]]])[:,:,2];q={'scope':'Existing held failure posthoc; actual source author keys only here in evaluator, no fit; fixed old face ID209','rest_area_mm2':area(G[f]),'binding_triangles':i[f].tolist(),'binding_barycentric_nonzero_counts':np.sum(b[f]>1e-9,axis=1).tolist(),'rest_normal_angle_range_deg':[float(np.degrees(np.arccos(np.clip(x,-1,1))))for x in (N@N.T)[np.triu_indices(3,1)]],'axes':[]}
for k in (0,1):
 n1=frame((P+a['body_keys'][k])[F[i[f]]])[:,:,2]
 q['axes'].append({'name':['Chest_L','Spine_L'][k],'author_endpoint_area_mm2':area(G[f]+truth[k,f]),'B_endpoint_area_mm2':area(G[f]+B[k,f]),'max_abs_per_coordinate_endpoint_error_mm':float(np.max(np.abs(B[k,f]-truth[k,f]))*1000),'triangle_normal_rotation_deg':np.degrees(np.arccos(np.clip((N*n1).sum(1),-1,1))).tolist()})
(D/'binding-failure-diagnosis.json').write_text(json.dumps(q,indent=2)+'\n')
