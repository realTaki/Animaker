"""Actual original source neutral/Left observations only; Right metadata/qualifying amplitude, no predicted target."""
from pathlib import Path
import sys,json,hashlib,time
import numpy as np
from scipy.spatial.transform import Rotation
D=Path(__file__).resolve().parent;C=Path('${ANIMAKE_HISTORICAL_REPO_ROOT}');sys.path.insert(0,str(C/'base/qa'))
from posed_glb import PosedGLB
P=C/'dist/pilot/anime-pilot-quad.glb';sh=hashlib.sha256(P.read_bytes()).hexdigest();assert sh=='debe36af559354a29572f48dccbe0bfddf70018e7152dc8594b22494dd884ede'
m=PosedGLB(P);clipNames=['Helm_Loop','Helm_Left','Helm_Right'];base,le,ri=[m.clip(x)for x in clipNames]
def track(a):
 out={}
 for ch in a['channels']:
  target=ch['target'];k=(target['node'],target['path']);assert k not in out
  s=a['samplers'][ch['sampler']];t=m.array(s['input']).ravel();q=m.array(s['output'])
  out[k]={'t':t,'v':q,'sampler':ch['sampler'],'input':s['input'],'output':s['output'],'interpolation':s.get('interpolation','LINEAR')}
 return out
n,l,r=map(track,[base,le,ri]);assert n.keys()==l.keys()==r.keys()and len(n)==53
times=next(iter(n.values()))['t'];assert len(times)==121 and float(times[0])==0 and float(times[-1])==4
assert all(np.array_equal(t['t'],times)and t['interpolation']=='LINEAR'for z in [n,l,r]for t in z.values())
names={x['name']:i for i,x in enumerate(m.nodes)if 'name'in x};selected=[f'{k}_{side}'for k in ['clavicle','upperarm','lowerarm','hand']for side in ['l','r']]
nodeids=[names[x]for x in selected];pair=[names[x[:-1]+('r'if x[-1]=='l'else'l')]for x in selected]
assert all((k,'rotation')in n for k in nodeids)
M=np.diag([-1.,1.,1.]);W=m.world();Qrest=np.asarray([W[m.parent[k]][:3,:3]for k in nodeids]);Qsource=np.asarray([W[m.parent[k]][:3,:3]for k in pair]);Qneutral=np.asarray([[w[m.parent[k]][:3,:3]for k in nodeids]for w in [m.world(moved=m._at_time('Helm_Loop',float(t)))for t in times]])
other=Qneutral[:,[nodeids.index(k)for k in pair]]
restC=np.swapaxes(Qrest,-1,-2)@M@Qsource;timeC=np.swapaxes(Qneutral,-1,-2)@M@other
orth=max(float(abs(Qneutral@np.swapaxes(Qneutral,-1,-2)-np.eye(3)).max()),float(abs(Qrest@np.swapaxes(Qrest,-1,-2)-np.eye(3)).max()))
assert orth<1e-5 and abs(np.linalg.det(Qneutral)-1).max()<1e-5 and abs(np.linalg.det(timeC)+1).max()<1e-5
deltaC=Rotation.from_matrix((timeC@np.swapaxes(restC,-1,-2)).reshape(-1,3,3)).magnitude().reshape(len(times),8)*180/np.pi
# Target metadata/eligibility only; report native amplitudes relative to exact same neutral.
report=[]
for i,k in enumerate(nodeids):
 a,b,c=[Rotation.from_quat(z[k,'rotation']['v'])for z in [n,l,r]];dl=(b*a.inv()).magnitude()*180/np.pi;dr=(c*a.inv()).magnitude()*180/np.pi;rest_error=np.linalg.norm(W[k][:3,3]-M@W[pair[i]][:3,3])*1000
 report.append({'target_node':selected[i],'source_pair':m.nodes[pair[i]]['name'],'left_author_amplitude_max_deg':float(dl.max()),'right_author_amplitude_max_deg_metadata_only':float(dr.max()),'actual_bind_mirror_pivot_error_mm':float(rest_error),'rest_to_actual_neutral_frame_reflection_diff_deg_min_median_max':[float(deltaC[:,i].min()),float(np.median(deltaC[:,i])),float(deltaC[:,i].max())]})
# Actual neutral/Left selected source values and calibrated parent frames only; no Right arrays stored here.
q0=np.stack([n[k,'rotation']['v']for k in nodeids],axis=1).astype('<f4');ql=np.stack([l[k,'rotation']['v']for k in nodeids],axis=1).astype('<f4')
np.savez_compressed(D/'private-input-neutral-left.npz',times=times.astype('<f4'),nodeids=np.asarray(nodeids),pair_index=np.asarray([nodeids.index(k)for k in pair]),neutral=q0,left=ql,static_rest_reflect_parent=restC,neutral_pose_reflect_parent=timeC)
# Affected ownership through true skeleton descendants and skin weights; exact same original source geometry.
desc=set(nodeids);todo=list(nodeids)
while todo:
 k=todo.pop()
 for x in m.nodes[k].get('children',[]):
  if x not in desc:desc.add(x);todo.append(x)
owners=[];private={}
for i,pr,name,p in m.surfaces():
 at=p['attributes'];V=m.array(at['POSITION']);F=m.triangles(name,p);W0=None
 if 'skin'in m.nodes[i]:
  js=np.hstack([m.array(at[k])for k in at if k.startswith('JOINTS_')]).astype(int);ws=np.hstack([m.array(at[k])for k in at if k.startswith('WEIGHTS_')]);joint_ids=np.asarray(m.doc['skins'][m.nodes[i]['skin']]['joints']);W0=np.zeros((len(V),len(joint_ids)))
  for k in range(js.shape[1]):np.add.at(W0,(np.arange(len(V)),js[:,k]),ws[:,k])
  assert W0.sum(1).min()>0
  W0/=W0.sum(1,keepdims=True);sel=(np.isin(joint_ids[js],list(desc))&(ws>0)).any(1)
 else:sel=np.full(len(V),i in desc)
 if not sel.any():continue
 # Deformation-compatible exact duplicate grouping: same actual bind P, true normalized effective W,
 # and every source POSITION morph delta if present. Keep source raw I face IDs.
 K=np.hstack([V]+([W0]if W0 is not None else[])+[m.array(k['POSITION'])for k in p.get('targets',[])if 'POSITION'in k])
 _,first,ix=np.unique(K,axis=0,return_index=True,return_inverse=True);assert np.array_equal(sel,sel[first[ix]])
 I=ix[F];S=sel[F].any(1);deg=(np.diff(np.sort(I,axis=1),axis=1)==0).any(1)
 owners.append({'owner':name,'actual_raw_V':len(V),'actual_T':len(F),'deformation_compatible_weld_V':len(first),'affected_raw_V':int(sel.sum()),'affected_weld_V':int(sel[first].sum()),'affected_T':int(S.sum()),'inherited_selected_welded_degenerate_T':int((S&deg).sum()),'actual_position_morph_targets':sum('POSITION'in k for k in p.get('targets',[]))})
 token=f'o{len(owners)}';owners[-1]['private_token']=token;private[token+'_I']=I;private[token+'_first']=first;private[token+'_ix']=ix;private[token+'_affected']=sel;private[token+'_selected']=S
np.savez_compressed(D/'private-affected-domain.npz',**private)
rec={'scope':'actual original native Pilot steering source metadata, neutral/Left input frames only and Right qualifying amplitude metadata, no candidate, no target errors or held samples. Exact same original source 53 channels and 121 key times over 4s.','source_SHA256':sh,'source_native_clip_roster':[{'name':a['name'],'channels':len(a['channels'])}for a in [base,le,ri]],'actual_source_time_key_count':len(times),'duration_s':float(times[-1]),'channel_pair_metadata':report,'maximum_neutral_parent_orthonormality_error':orth,'selected_8_nodes':nodeids,'descendant_nodes':len(desc),'actual_affected_owners':owners,'source_native_total_owners':len(list(m.surfaces())),'source_input_observations_SHA256':hashlib.sha256((D/'private-input-neutral-left.npz').read_bytes()).hexdigest(),'source_domain_SHA256':hashlib.sha256((D/'private-affected-domain.npz').read_bytes()).hexdigest(),'right_target_arrays_excluded_from_source_input':True}
(D/'source-qualification.json').write_text(json.dumps(rec,indent=2)+'\n');print(json.dumps(rec,indent=2))
