"""Actual source old neutral optic chart, posterior ray clearance and skin support, no candidate."""
import json,hashlib,sys
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
D=Path(__file__).parent;sys.path.insert(0,__import__('os').path.expandvars('${ANIMAKE_REPO}'))
from base.qa.posed_glb import PosedGLB
P=Path(__import__('os').path.expandvars('${ANIMAKE_MANJU_OPTICAL_TANGENT_WORK}/candidate.glb'));sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(P)=='c0ffcfa29b0891ee834d14aabf51688571838f2fb7f8119ef941df7a928a907d'
A=PosedGLB(P);S={n:(i,k,p)for i,k,n,p in A.surfaces()};m=json.loads((D/'private-native-rings.json').read_text());C=json.loads((D/'private-chart.json').read_text())
hp=S['head/0'][2];H=A.array(hp['attributes']['POSITION']);F=A.triangles('head/0',hp);Q,inv=np.unique(H,axis=0,return_inverse=True);G=inv[F];E=np.unique(np.sort(np.vstack((G[:,[0,1]],G[:,[1,2]],G[:,[2,0]])),axis=1),axis=0)
dd=np.linalg.norm(Q[E[:,1]]-Q[E[:,0]],axis=1);g=coo_matrix((np.r_[dd,dd],(np.r_[E[:,0],E[:,1]],np.r_[E[:,1],E[:,0]])),shape=(len(Q),len(Q))).tocsr()
tri=H[F];v1=tri[:,1]-tri[:,0];v2=tri[:,2]-tri[:,0]
rows={};regions={};distances={}
for s in ('R','L'):
 p=S[f'eye.{s}/0'][2];q=A.array(p['attributes']['POSITION']);f=A.triangles(f'eye.{s}/0',p)
 rr=np.array(m[s]['eye_raw_rows']['6']);hs=np.array(m[s]['skin_raw_ids']);assert np.array_equal(q[rr],H[hs]);axes=np.asarray(C[s]['axes']);O=np.asarray(C[s]['center'])
 x=(q-O)@axes.T*1000;R=x[rr];l,r=C[s]['canthi_ring_indices'];upper=np.asarray(C[s]['upper_ring_indices']);lower=np.asarray(C[s]['lower_ring_indices'])
 assert np.all(np.diff(R[upper,0])>0)and np.all(np.diff(R[lower,0])>0)
 xy=x[f,:,:] if False else x[f]
 N=np.cross(xy[:,1]-xy[:,0],xy[:,2]-xy[:,0])
 assert np.all(N[:,2]*N[0,2]>0)
 # ray entry with direction inward into skull; examine original optic inner center + rings1..4.
 ids=np.r_[m[s]['eye_center_raw_id'],*(m[s]['eye_raw_rows'][str(k)]for k in (1,2,3,4))]
 direction=-axes[2];h=np.cross(direction,v2);det=np.einsum('ij,ij->i',v1,h);ok=np.abs(det)>1e-12;iv=np.divide(1,det,out=np.zeros_like(det),where=ok)
 depth=[]
 for j in ids:
  a=q[j]-tri[:,0];u=np.einsum('ij,ij->i',a,h)*iv;b=np.cross(a,v1);v=b@direction*iv;t=np.einsum('ij,ij->i',v2,b)*iv
  valid=ok&(u>=-1e-8)&(v>=-1e-8)&(u+v<=1+1e-8)&(t>.0005)
  depth.append(float(t[valid].min()*1000)if valid.any()else None)
 finite=np.asarray([x for x in depth if x is not None]);clear=float(finite.min())
 w=R[r,0]-R[l,0];height=np.ptp(R[:,1]);chosen=min(height/2,clear*.25)
 dist=dijkstra(g,directed=False,indices=inv[hs],min_only=True)*1000;regions[s]=dist<28.;distances[s]=dist
 full_width=[]
 for j in np.linspace(R[l,0],R[r,0],101):
  a=np.interp(j,R[upper,0],R[upper,1]);b=np.interp(j,R[lower,0],R[lower,1]);full_width.append(a-b)
 rows[s]={'actual_eye_front_V':len(q),'actual_eye_front_T':len(f),'actual_rim_exact36':True,'actual_front_normal_depth_minmax_mm':[float(x[:,2].min()),float(x[:,2].max())],'actual_rim_depth_range_mm':[float(R[:,2].min()),float(R[:,2].max())],'chart_projected_width_height_mm':[float(w),float(height)],'optic_source_inner_inward_ray_count':len(depth),'optic_source_rays_with_head_hit_count':len(finite),'inner_back_first_head_hit_mm_min_p50_max':np.percentile(finite,[0,50,100]).tolist(),'fixed_posterior_extent_mm':float(chosen),'clearance_method':'native head first ray behind optic, excluding <0.5mm; extent=min(half actual aperture height,quarter min observed clear). This is a private inferred shell support, not source eyeball truth.','support_radius_mm':28.,'local_skin_support_physical_rows':int(regions[s].sum()),'local_skin_support_raw_rows':int(regions[s][inv].sum()),'center_max_aperture_gap_mm':float(max(full_width)),'cap_posterior_direction':'actual aperture chart inward'}
ov=regions['R']&regions['L']
out={'source_sha256':sha(P),'eyes':rows,'both_support_overlap_physical_rows':int(ov.sum()),'minimum_rim_mesh_distance_mm':float(distances['R'][inv[np.asarray(m['L']['skin_raw_ids'])]].min()),'scope':'Actual source optic front native aperture and head ray clearance. Back shell depth is a supported editable inference, not reconstructed source eye globe.'}
(D/'preflight.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
