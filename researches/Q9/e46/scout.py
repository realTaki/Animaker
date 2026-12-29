"""Actual source-only original Willow knee and native motion census; no fit/output."""
from pathlib import Path
import sys,json,hashlib,collections
import numpy as np
from scipy.spatial.transform import Rotation
C=Path('${ANIMAKE_HISTORICAL_REPO_ROOT}');sys.path.insert(0,str(C/'base/qa'))
from posed_glb import PosedGLB
D=Path(__file__).resolve().parent;S=C/'dist/willow/willow-wardrobe.glb';sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();m=PosedGLB(S)
node,_,name,p=next(x for x in m.surfaces()if x[2]=='Bare leg r/0');P=m.array(p['attributes']['POSITION']);F=m.triangles(name,p)
skin=m.doc['skins'][m.nodes[node]['skin']];js=skin['joints'];by={m.nodes[k]['name']:i for i,k in enumerate(js)}
ib=m.array(skin['inverseBindMatrices']).reshape(-1,4,4).transpose(0,2,1);B=np.linalg.inv(ib)
print('actual',node,name,len(P),len(F),len(js),'source',sha(S))
print('names',[(k,m.nodes[v]['name'])for k,v in enumerate(js)])
J=m.array(p['attributes']['JOINTS_0']).astype(int);W=m.array(p['attributes']['WEIGHTS_0'])
# Source-only native author W evaluator support census; no method, candidate, region selection or fit.
print('nonzero bone support',[(m.nodes[js[k]]['name'],int(np.sum((J==k)&(W>0)))) for k in np.unique(J[W>0])])
for nm in ['thigh_r','calf_r','foot_r','knee_r_0','knee_r_1']:
 if nm in by:print(nm,by[nm],B[by[nm],:3,3].tolist())
if 'calf_r' not in by:
 raise SystemExit('missing source local knee roster')
# Geometry-only actual fixed axial band, knee center at original calf root.
hip=B[by['thigh_r'],:3,3];knee=B[by['calf_r'],:3,3];ankle=B[by['foot_r'],:3,3];u=(ankle-hip);u/=np.linalg.norm(u)
z=(P-knee)@u;center=np.linalg.norm((P-knee)-z[:,None]*u,axis=1);roi=np.flatnonzero(abs(z)<=.075)
print('actual geom band raw count75mm',len(roi), 'raw axial range',z.min(),z.max(),'rad',np.quantile(center[roi],[0,.5,1]))
print('source author support census in fixed geom-selected band',[(m.nodes[js[k]]['name'],int(np.sum((J[roi]==k)&(W[roi]>0))))for k in np.unique(J[roi][W[roi]>0])])
# actual native original joint relative rotation variation
motion=[];wanted=['thigh_r','calf_r','foot_r','knee_r_0','knee_r_1']
for a in m.doc['animations'][:5]:
 name=a['name'];r={}
 for ch in a['channels']:
  nd=m.nodes[ch['target']['node']]['name'];pa=ch['target']['path'];sam=a['samplers'][ch['sampler']]
  if nd not in wanted:continue
  v=m.array(sam['output']);v=v.reshape(-1,4 if pa=='rotation' else 3)
  if pa=='rotation':
   q=Rotation.from_quat(v);ang=(q[0].inv()*q).magnitude()*180/np.pi
   r[nd+' rotation']={'max_delta_deg':float(ang.max()),'keys':len(v)}
  else:r[nd+' '+pa]={'max_delta':float(np.max(np.linalg.norm(v-v[0],axis=1))),'keys':len(v)}
 rec={'clip':name,'duration':m.clip_length(name),'actual_native_joint_tracks':r};motion.append(rec);print(name,r)
# source neutral only graph/true geometry ROI; no held optical target observability yet.
out={'source_sha256':sha(S),'source_part':f'{node}:Bare leg r/0','source_raw_vertices':len(P),'source_triangles':len(F),'source_joint_count':len(js),'actual_geometry_only_75mm_axial_knee_rows':len(roi),'actual_raw_native_source_nonzero_bones_all':[(m.nodes[js[k]]['name'],int(np.sum((J==k)&(W>0)))) for k in np.unique(J[W>0])],'actual_geometry_selected_source_support_census_evaluator_only':[(m.nodes[js[k]]['name'],int(np.sum((J[roi]==k)&(W[roi]>0))))for k in np.unique(J[roi][W[roi]>0])],'actual_native_motion_tracks':motion}
(D/'source-scout.json').write_text(json.dumps(out,indent=2)+'\n');np.savez_compressed(D/'private-source-knee-geom.npz',P=P,F=F,idx=roi,hip=hip,knee=knee,ankle=ankle,source_part_node=node)
