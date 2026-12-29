"""Actual semantic aperture, shared P/W, measured local native graph support; no candidate."""
import sys,json,hashlib
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
D=Path(__file__).parent;sys.path.insert(0,__import__('os').path.expandvars('${ANIMAKE_REPO}'))
from base.qa.posed_glb import PosedGLB
P=Path(__import__('os').path.expandvars('${ANIMAKE_MANJU_OPTICAL_TANGENT_WORK}/candidate.glb'))
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(P)=='c0ffcfa29b0891ee834d14aabf51688571838f2fb7f8119ef941df7a928a907d'
A=PosedGLB(P);s={n:(i,k,p)for i,k,n,p in A.surfaces()};mp=json.loads((D/'private-native-rings.json').read_text())
hp=s['head/0'][2];h=A.array(hp['attributes']['POSITION']);F=A.triangles('head/0',hp);Q,inv=np.unique(h,axis=0,return_inverse=True);G=inv[F];E=np.unique(np.sort(np.vstack((G[:,[0,1]],G[:,[1,2]],G[:,[2,0]])),axis=1),axis=0)
dd=np.linalg.norm(Q[E[:,1]]-Q[E[:,0]],axis=1);assert dd.min()>0
S=coo_matrix((np.r_[dd,dd],(np.r_[E[:,0],E[:,1]],np.r_[E[:,1],E[:,0]])),shape=(len(Q),len(Q))).tocsr()
rows={};regions={};private={}
for side in ('R','L'):
 m=mp[side];name=f'eye.{side}/0';p=s[name][2];q=A.array(p['attributes']['POSITION']);C=q[m['eye_center_raw_id']];rr=np.array(m['eye_raw_rows']['6']);hs=np.array(m['skin_raw_ids']);assert np.array_equal(q[rr],h[hs])
 assert all(np.array_equal(A.array(p['attributes'][k])[rr],A.array(hp['attributes'][k])[hs])for k in ('JOINTS_0','WEIGHTS_0'))
 raw=np.asarray(m['axis_rows']);N=np.cross(*raw);N/=np.linalg.norm(N);N*=np.sign(N[2]);up=np.array([0.,1.,0.])-N*N[1];up/=np.linalg.norm(up);U=np.cross(up,N);U*=np.sign(U[0]);axes=np.vstack((U,up,N))
 chart=(q-C)@axes.T*1000; rim=chart[rr];l,r=int(np.argmin(rim[:,0])),int(np.argmax(rim[:,0]))
 # actual closed oriented arc from left min to right max in both directions
 def path(k,stop,step):
  out=[k]
  while k!=stop:k=(k+step)%len(rr);out.append(k)
  return np.asarray(out,int)
 a,b=path(l,r,1),path(l,r,-1)
 chord=lambda x:np.interp(x,rim[[l,r],0],rim[[l,r],1])
 def meanh(ix):return float(np.mean(rim[ix,1]-chord(rim[ix,0])))
 upper,lower=(a,b)if meanh(a)>meanh(b)else (b,a)
 assert np.all(np.diff(rim[upper,0])>0)and np.all(np.diff(rim[lower,0])>0)
 assert np.all((rim[upper,1]-chord(rim[upper,0]))>=-1e-9)and np.all((rim[lower,1]-chord(rim[lower,0]))<=1e-9)
 Dg=dijkstra(S,directed=False,indices=inv[hs],min_only=True)*1000;region=Dg<18.;regions[side]=region
 hrel=chart[:,1]-chord(chart[:,0]);protected=(hrel<=1e-9)
 assert protected[m['eye_center_raw_id']]
 rows[side]={'raw_eye_V':len(q),'eye_T':len(A.triangles(name,p)),'physical_skin_support_V':int(region.sum()),'raw_skin_support_V':int(region[inv].sum()),'support_radius_mm':18.,'true_rim_P_J_W_exact':True,'upper_arc_stations':len(upper),'lower_arc_stations':len(lower),'canthus_indices': [l,r],'rim_projected_width_mm':float(rim[r,0]-rim[l,0]),'rim_projected_height_mm':float(np.ptp(rim[:,1])),'chord_height_at_center_mm':float(chord(0)),'center_protected':bool(protected[m['eye_center_raw_id']]),'optic_nonpositive_chord_H_count':int(protected.sum()),'optic_positive_chord_H_count':int((~protected).sum()),'max_upper_rim_H_mm':float((rim[upper,1]-chord(rim[upper,0])).max()),'upper_rim_max_candidate_descent_mm':float(.75*(rim[upper,1]-chord(rim[upper,0])).max()),'skin_welded_V':len(Q)}
 private[side]={'axes':axes.tolist(),'center':C.tolist(),'canthi_ring_indices':[l,r],'upper_ring_indices':upper.tolist(),'lower_ring_indices':lower.tolist()}
assert not np.any(regions['R']&regions['L'])
out={'source_sha256':sha(P),'scope':'Actual semantic aperture arcs and physically local skin graph support, no output geometry or fit. Chart x extrema are original peripheral canthi anchors, upper/lower ordered monotone paths; fixed lower and center.', 'eyes':rows,'overlap_skin_support_physical_V':int(np.sum(regions['R']&regions['L'])),'native_original_clip_names':[j['name']for j in A.doc['animations']]}
(D/'preflight.json').write_text(json.dumps(out,indent=2)+'\n');(D/'private-chart.json').write_text(json.dumps(private,indent=2)+'\n');print(json.dumps(out,indent=2))
