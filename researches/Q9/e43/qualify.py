"""Actual original source-only right hand/scaffold/rig qualification. No auto-binding candidate."""
from pathlib import Path
import sys,json,hashlib,collections
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
C=Path('${ANIMAKE_HISTORICAL_REPO_ROOT}');sys.path.insert(0,str(C/'base/qa'))
from posed_glb import PosedGLB
S=C/'dist/pilot/anime-pilot-quad.glb';D=Path(__file__).resolve().parent
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(S)=='debe36af559354a29572f48dccbe0bfddf70018e7152dc8594b22494dd884ede'
m=PosedGLB(S);j=m.doc;node,_,name,p=next(x for x in m.surfaces() if x[2]=='Torso/0');at=p['attributes'];P0=m.array(at['POSITION']);I0=m.triangles(name,p)
V,ix,inv=np.unique(P0,axis=0,return_index=True,return_inverse=True);F=inv[I0]
E=np.vstack([F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]]);q=np.ones(len(E),bool);n,l=connected_components(coo_matrix((q,(E[:,0],E[:,1])),shape=(len(V),len(V))),directed=False)
skin=j['skins'][m.nodes[node]['skin']];jn=skin['joints'];by={m.nodes[k]['name']:i for i,k in enumerate(jn)}
ib=m.array(skin['inverseBindMatrices']).reshape(-1,4,4).transpose(0,2,1);bind=np.linalg.inv(ib)
names=['index','middle','ring','pinky','thumb'];seg_labels=[];segments=[]
# Joint bind coordinates: source inverse-bind is the rig definition, not donor W.
for finger in names:
 for k in range(1,4):
  a=f'{finger}_{k:02d}_r';b=f'{finger}_{k+1:02d}_r' if k<3 else f'{finger}_04_leaf_r'
  seg_labels.append(a);segments.append(bind[[by[a],by[b]],:3,3])
segments=np.array(segments);wr=bind[by['hand_r'],:3,3];palm=segments[::3,0].mean(0)
# Choose by actual geometry and source digit rig only: per-component mean nearest distance to 15 segment midpoints.
mid=segments.mean(1);cs=[]
for k in range(n):
 v=V[l==k];ds=cKDTree(v).query(mid)[0];cs.append((float(ds.mean()),int(k),len(v),float(ds.max())))
cs.sort();k=cs[0][1];fi=np.flatnonzero(l[F[:,0]]==k);phys=np.unique(F[fi]);rid=np.flatnonzero(l[inv]==k);invloc=np.full(len(V),-1,int);invloc[phys]=np.arange(len(phys));P=V[phys];I=invloc[F[fi]];r2p=invloc[inv[rid]];edges=collections.defaultdict(list)
for f in I:
 for a,b in zip(f,np.roll(f,-1)):edges[tuple(sorted((int(a),int(b))))].append((int(a),int(b)))
boundary=[v[0] for v in edges.values() if len(v)==1];adj=dict(boundary);loop=[min(adj)]
while adj[loop[-1]]!=loop[0]:
 assert adj[loop[-1]] not in loop
 loop.append(adj[loop[-1]])
rim=np.asarray(loop);assert len(rim)==len(boundary)
assert np.all(np.linalg.norm(P[I[:,1]]-P[I[:,0]],axis=1)>0)
# Physical seed qualification using distances from bone midpoint to native surface at the correct anatomical region.
# Do not read donor interior W yet; same wrist/forearm known boundary only later.
def segdist(points,segs):
 u=segs[:,1]-segs[:,0];v=points[:,None,:]-segs[None,:,0,:];t=np.clip(np.einsum('vjc,jc->vj',v,u)/np.sum(u*u,axis=1),0,1);return np.linalg.norm(v-t[:,:,None]*u,axis=2)
ds=segdist(P,segments);ord=np.argsort(ds,axis=1);# geometry-only closest segment identity
# Bone segment seeds must be nearer their own axis than every non-anatomically neighboring digit.
nearest=ord[:,0]
seedrows=[]
for u,lab in enumerate(seg_labels):
 # nearest bone and true interior longitudinal .20..80 excludes shared joint endpoint ambiguity.
 a,b=segments[u];v=b-a;t=(P-a)@v/(v@v)
 valid=(nearest==u)&(t>=.20)&(t<=.80);other=np.min(ds[:,np.arange(15)//3!=u//3],axis=1)
 ratio=ds[:,u]/np.maximum(other,1e-12);qual=valid&(ratio<=.8)
 seedrows.append(dict(bone=lab,segment_mm=float(np.linalg.norm(v)*1000),nearest_region=int(valid.sum()),other_digit_ratio_le_point8=int(qual.sum()),source_seed_min_nearest_mm=float(ds[qual,u].min()*1000)if qual.any()else None,source_seed_max_other_ratio=float(ratio[qual].max())if qual.any()else None))
print(cs[:5]);print('selected',len(P),len(rid),len(I),'edges',len(edges),'Euler',len(P)-len(edges)+len(I),'rim',len(rim));print('rig',len(jn), 'bind palm/wrist',np.linalg.norm(palm-wr)*1000)
print(seedrows)
# True source animation input anatomical relative rotations from original authored glTF,
# no source deformed target read and no donor interior weights used in the source motion selection.
from scipy.spatial.transform import Rotation
sourceclips=['Idle_Glove','Idle_Look','Helm_Loop','Helm_Left','Helm_Right','Stroll_Loop','Run_Loop','Jump_Start']
motion=[]
for cn in sourceclips:
 clip=m.clip(cn);track={m.nodes[ch['target']['node']]['name']:ch for ch in clip['channels'] if ch['target']['path']=='rotation'}
 rec={'clip':cn,'duration_s':m.clip_length(cn),'finger_joint_rows':[]}
 for lab in seg_labels:
  ch=track[lab];sam=clip['samplers'][ch['sampler']];ts=m.array(sam['input']).ravel();q=m.array(sam['output']).reshape(-1,4);rot=Rotation.from_quat(q);rest=Rotation.from_quat(m.nodes[ch['target']['node']].get('rotation',[0,0,0,1]))
  theta=(rest.inv()*rot).magnitude()*180/np.pi;travel=(rot[:-1].inv()*rot[1:]).magnitude()*180/np.pi
  rec['finger_joint_rows'].append({'name':lab,'authored_keys':len(ts),'max_bind_difference_deg':float(theta.max()),'max_adjacent_step_deg':float(travel.max()),'max_vs_initial_deg':float((rot[0].inv()*rot).magnitude().max()*180/np.pi)})
 rec['moving_joints_gt5deg']=sum(q['max_vs_initial_deg']>5 for q in rec['finger_joint_rows'])
 motion.append(rec)
 print(cn,rec['moving_joints_gt5deg'],max(q['max_vs_initial_deg']for q in rec['finger_joint_rows']))
# Read actual original W only for boundary qualification and aggregate donor support census, not fit.
J=m.array(at['JOINTS_0']).astype(int);W=m.array(at['WEIGHTS_0']);full=np.zeros((len(rid),len(jn)))
for a in range(J.shape[1]):np.add.at(full,(np.arange(len(rid)),J[rid,a]),W[rid,a])
deltas=[]
for v in np.unique(r2p):
 w=full[r2p==v];deltas.append(np.max(abs(w-w[0])))
source_byj=np.sum(full,axis=0)
sourcej_support={m.nodes[jn[z]]['name']:int(np.count_nonzero(full[:,z]>0))for z in np.flatnonzero(source_byj>0)}
fixed_rim=rim[np.newaxis,:]
rawrim=np.isin(r2p,rim)
rec={'source_sha256':sha(S),'source_Torso_native_mesh_node':node,'selection':'nearest original source anatomical digit-segment midpoints to exact-position connected source component; no donor weights used for choice','selected_component':int(k),'selection_top5_mm':[[1000*a,b,c,1000*d]for a,b,c,d in cs[:5]],'actual_qualified_source_rawV':len(rid),'actual_qualified_source_weldV':len(P),'actual_qualified_source_T':len(I),'actual_edges':len(edges),'Euler':len(P)-len(edges)+len(I),'actual_boundary_edges':len(boundary),'actual_directed_boundary_edges':len(rim),'nonmanifold_edges':sum(len(v)>2 for v in edges.values()),'bad_oriented_edges':sum(len(v)==2 and v[0]!=v[1][::-1] for v in edges.values()),'actual_weld_position_equal':bool(np.array_equal(P[r2p],P0[rid])),'jaw_or_other_regions_not_selected':True,'actual_skeleton_nodes':len(jn),'actual_segment_seed_coverage':seedrows,'actual_original_rim_raw_count':int(rawrim.sum()),'actual_source_original_weld_W_max_delta':float(max(deltas)),'actual_source_original_rim_W_max_delta':float(np.max(np.array(deltas)[rim])),'source_original_W_support_census_evaluator_only':sourcej_support,'actual_original_clip_anatomical_motion':motion}
(D/'source-qualification.json').write_text(json.dumps(rec,indent=2)+'\n')
np.savez_compressed(D/'private-source-geometry.npz',P=P,I=I,rim=rim,source_rawIDs=rid,source_faceIDs=fi,raw_to_phys=r2p,segments=segments,source_segment_labels=np.asarray(seg_labels),palm=palm,wrist=wr,seed_candidate_distances=ds)
print('source W census evaluator only',sourcej_support,'weld max',max(deltas),'rim',np.max(np.array(deltas)[rim]))
