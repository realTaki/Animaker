"""Original user-owned Willow native bare-leg physical topology/seams/source motion, read-only."""
from pathlib import Path
import sys,json,hashlib,collections
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
C=Path('${ANIMAKE_HISTORICAL_REPO_ROOT}');sys.path.insert(0,str(C/'base/qa'))
from posed_glb import PosedGLB
D=Path(__file__).resolve().parent;S=C/'dist/willow/willow-wardrobe.glb';sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();m=PosedGLB(S)
node,idx,name,p=next(x for x in m.surfaces()if x[2]=='Bare leg r/0');at=p['attributes'];P0=m.array(at['POSITION']);F0=m.triangles(name,p);P,ix,inv,counts=np.unique(P0,axis=0,return_index=True,return_inverse=True,return_counts=True);F=inv[F0]
edges=collections.defaultdict(list);rawE=collections.Counter()
for f0,f in enumerate(F):
 for a,b in zip(f,np.roll(f,-1)):edges[tuple(sorted((int(a),int(b))))].append((int(a),int(b),f0))
 for a,b in zip(F0[f0],np.roll(F0[f0],-1)):rawE[tuple(sorted((int(a),int(b))))]+=1
bdy=[z[0][:2]for z in edges.values()if len(z)==1];nbor=collections.defaultdict(list)
for a,b in bdy:nbor[a].append(b);nbor[b].append(a)
loops=[];seen=set()
for i in nbor:
 if i in seen:continue
 t=[i];seen.add(i);q=[i]
 while q:
  for j in nbor[q.pop()]:
   if j not in seen:seen.add(j);q.append(j);t.append(j)
 loops.append(t)
rawraw=np.flatnonzero(counts>1)
# actual source charts/split UV and original semantic attribute agreement at physical weld
info={};locked=set(np.concatenate(loops).tolist())|set(rawraw.tolist())
for key,v in at.items():
 x=m.array(v);delta=[np.max(abs(x[inv==k].astype(float)-x[ix[k]].astype(float)))for k in rawraw]
 info[key]={'native_rows':len(x),'max_physical_duplicate_delta':float(max(delta,default=0)),'physical_duplicate_rows_with_distinct_value':int(sum(a>0 for a in delta))}
# Exact native physical geometry, source pose joint transforms; source skin link original. 
E=np.asarray(list(edges),int);n,l=connected_components(coo_matrix((np.ones(len(E)),(E[:,0],E[:,1])),shape=(len(P),len(P))),directed=False)
J=m.array(at['JOINTS_0']).astype(int);W=m.array(at['WEIGHTS_0']);skin=m.doc['skins'][m.nodes[node]['skin']];jn=skin['joints'];by={m.nodes[i]['name']:k for k,i in enumerate(jn)}
bind=np.linalg.inv(m.array(skin['inverseBindMatrices']).reshape(-1,4,4).transpose(0,2,1));hip=bind[by['thigh_r'],:3,3];knee=bind[by['calf_r'],:3,3];ankle=bind[by['foot_r'],:3,3];u=(ankle-hip);u/=np.linalg.norm(u);station=(P-knee)@u
source_pose=[]
# Design source train actual original source motion phases (not held output), static source controls known sampler input.
for clip,f in [('Cloth turn and rest',.2),('Cloth turn and rest',.4),('Cloth turn and rest',.6)]:
 t=f*m.clip_length(clip);v=m.parts(only=('Bare leg r/0',),clip=clip,time=t)[0].points;Q=v[ix];L=np.linalg.norm(Q[E[:,0]]-Q[E[:,1]],axis=1);L0=np.linalg.norm(P[E[:,0]]-P[E[:,1]],axis=1);edge_station=station[E].mean(1);band=abs(edge_station)<.075
 rr=abs(L-L0)/np.maximum(L0,1e-12)
 st={'clip':clip,'phase':f,'actual_time_s':t,'physical_duplicate_pose_max_mm':float(np.max(np.linalg.norm(v-Q[inv],axis=1))*1000),'knee_band_edges':int(band.sum()),'knee_band_actual_edge_relative_change_p95':float(np.quantile(rr[band],.95)),'whole_actual_edge_relative_change_p95':float(np.quantile(rr,.95)),'max_edge_relative_change':float(rr.max())}
 source_pose.append(st)
 print(st)
K=m.doc['accessors'][at['POSITION']]
out={'source_sha256':sha(S),'source_part':name,'source_node_id':node,'source_rawV':len(P0),'source_weldV':len(P),'source_T':len(F),'n_physical_components':n,'source_physical_E':len(E),'physical_Euler':len(P)-len(E)+len(F),'physical_boundary_edge_count':len(bdy),'physical_boundary_loop_sizes':[len(q)for q in loops],'physical_boundary_degree2':all(len(v)==2 for v in nbor.values()),'source_nonmanifold_edges':sum(len(q)>2 for q in edges.values()),'source_bad_directed_pairs':sum(len(q)==2 and q[0][:2]!=q[1][:2][::-1]for q in edges.values()),'source_raw_boundary_edges':sum(v==1 for v in rawE.values()),'source_physical_duplicate_group_count':len(rawraw),'source_protected_position_count':len(locked),'source_protected_station_extent_mm':[float(station[list(locked)].min()*1000),float(station[list(locked)].max()*1000)],'source_attribute_duplicate_deltas':info,'source_positive_skin_owner_counts':[(m.nodes[jn[k]]['name'],int(np.sum((J==k)&(W>0))))for k in np.unique(J[W>0])],'source_joint_bands_pose_train':source_pose,'joint_band_source_axial_extent_mm':[float(station.min()*1000),float(station.max()*1000)]}
(D/'source-scout.json').write_text(json.dumps(out,indent=2)+'\n')
np.savez_compressed(D/'private-source-geom.npz',P=P,I=F,rawP=P0,rawI=F0,rawToPhysical=inv,first=ix,lock=np.asarray(sorted(locked)),edge=E,station=station)
print({k:v for k,v in out.items()if k!='source_joint_bands_pose_train'})
