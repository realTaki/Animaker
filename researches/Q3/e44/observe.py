"""Source-only native known chart qualification and dephased input; no frame-family output/candidate."""
from native import *
import argparse,time

def transported(v,a,b):
 u=np.cross(a,b);s=np.linalg.norm(u);c=np.clip(a@b,-1,1)
 if s<1e-12:
  if c<=0:raise ValueError('antiparallel source tangents')
  z=v.copy()
 else:
  u/=s;z=v*c+np.cross(u,v)*s+u*(u@v)*(1-c)
 z-=b*(z@b);return z/np.linalg.norm(z)
def nearest_segment(P,Q):
 a=Q;b=np.roll(Q,-1,axis=0);e=b-a;d=P[:,None,:]-a[None,:,:];den=(e*e).sum(1);u=np.divide(np.einsum('qki,ki->qk',d,e),den,out=np.zeros(d.shape[:2]),where=den>1e-30);d-=np.clip(u,0,1)[:,:,None]*e;return np.sqrt(np.sum(d*d,axis=2).min(1))
def ring_sensitivity(r,deg):
 c,s=np.cos(np.radians(deg)),np.sin(np.radians(deg));R=np.array([[c,s,0],[-s,c,0],[0,0,1]]);z=r@R;a=np.linspace(0,1,9)[None,:,None];p=((1-a)*r[:,None,:]+a*np.roll(r,-1,axis=0)[:,None,:]).reshape(-1,3);q=((1-a)*z[:,None,:]+a*np.roll(z,-1,axis=0)[:,None,:]).reshape(-1,3);d=np.r_[nearest_segment(p,z),nearest_segment(q,r)]*1000.;return float(np.sqrt(np.mean(d*d)))
def main(args):
 D=args.out;D.mkdir(exist_ok=True,parents=True);pr=D/'private';pr.mkdir(exist_ok=True,mode=0o700);res={};t0=time.monotonic()
 for name,path in [('Pee-AvatarSample-A',args.pee),('Miry-imagine-anime',args.miry)]:
  start=time.monotonic();st=geometry(name,path);m=st['m'];P=st['P4'];t=st['t'];n,K,_=P.shape;assert n==SOURCES[name]['rows']and K==3;dom=np.arange(2,n-2);C=P.mean(1);dc=np.gradient(C,t,axis=0);T=dc/np.linalg.norm(dc,axis=1)[:,None];D1=np.gradient(T,t,axis=0);D1-=np.einsum('ni,ni->n',D1,T)[:,None]*T;cur=np.linalg.norm(D1,axis=1);TT=T[dom];CC=C[dom];DD=D1[dom];d=P[dom]-CC[:,None,:];ax=np.einsum('nki,ni->nk',d,TT);rad=d-ax[:,:,None]*TT[:,None,:];rr=np.linalg.norm(rad,axis=2);rmax=rr.max(1);sv=np.linalg.svd(rad,compute_uv=False);anis=sv[:,0]/np.maximum(sv[:,1],1e-15);rail=int(np.argmax(np.median(rr,axis=0)));nr=rr[:,rail];assert nr.min()>1e-7
  Ntrue=rad[:,rail]/nr[:,None];Btrue=np.cross(TT,Ntrue);f=np.stack([Ntrue,Btrue,TT],axis=1);frameerr=float(np.max(abs(f@np.transpose(f,(0,2,1))-np.eye(3))));assert np.linalg.det(f).min()>0.99999999
  profile=np.stack([np.einsum('nki,ni->nk',d,Ntrue),np.einsum('nki,ni->nk',d,Btrue),ax],axis=-1);assert np.max(abs(profile[:,rail,1]))<=1e-10 and np.min(profile[:,rail,0])>0
  roundtrip=CC[:,None,:]+profile[:,:,0,None]*Ntrue[:,None,:]+profile[:,:,1,None]*Btrue[:,None,:]+profile[:,:,2,None]*TT[:,None,:];er=float(np.max(abs(roundtrip-P[dom])))
  # Input-only geometric curvature jump metric, not A/B generated orientation path.
  jumps=[];raw=[];eligible=[];sensitivity=[]
  for j in range(1,len(dom)):
   i0,i1=dom[j-1],dom[j]
   if min(cur[i0],cur[i1])<=1e-6:continue
   v=transported(D1[i0]/cur[i0],T[i0],T[i1]);w=D1[i1]/cur[i1];theta=float(np.degrees(np.arccos(np.clip(v@w,-1,1))));q=min(theta,180-theta);raw.append(theta);jumps.append(q)
   if q>=30 and rmax[j]*1000>=4 and anis[j]>=1.5:
    eligible.append(int(j));a=ring_sensitivity(profile[j],30);b=ring_sensitivity(profile[j],-30);sensitivity.append(.5*(a+b))
  pool=float(np.sqrt(np.mean(np.asarray(sensitivity)**2)))if sensitivity else 0.;count=int(sum(z>=1 for z in sensitivity));rs=rmax*1000.
  packet=pr/f'{name}-common-frame-input.npz';truth=pr/f'{name}-private-evaluator-truth.npz';np.savez_compressed(packet,domain_rows=dom,known_arc_t=t[dom],known_centerline=CC,known_tangent=TT,known_curvature_vector=DD,phase_free_profile=profile,first_signed_rail_anchor=Ntrue[0]);np.savez_compressed(truth,domain_rows=dom,original_P4=P,true_material_frame_N=Ntrue,true_material_frame_B=Btrue,source_rawids=st['rawids'],source_rawcoords=st['rawcoords'],source_faceids=st['faceids'])
  # Native original actual source motion only. No A/B frame, no new view, no candidate.
  roots,names,poses=native_poses(m);rawids=st['rawids'];groups=st['groups'];u,first=np.unique(groups,return_index=True);sourceposes={};rest=None;dup=0.
  for label,turn in poses.items():
   pt=next(x for x in m.parts(turn=turn)if x.name==st['r']['name']);p=pt.points[rawids];v=pt.points[rawids[first]];w=float(np.max(abs(p-v[np.searchsorted(u,groups)])));dup=max(dup,w)
   if label=='rest':rest=v
   delta=np.linalg.norm(v-rest,axis=1)*1000.;sourceposes[label]={'actual_max_motion_mm':float(delta.max()),'actual_physical_fraction_moved_ge1mm':float((delta>=1).mean()),'actual_original_native_pose_duplicate_error_m':w}
  movement=any(x['actual_max_motion_mm']>=5 and x['actual_physical_fraction_moved_ge1mm']>=.2 for k,x in sourceposes.items()if k!='rest');gates={'exact_native_source_chart_raw_scope':True,'actual_at_least60pct_anisotropic_native_rows':float(np.mean(anis>=1.5))>=.6 and len(P)>=24,'actual_curvature_frame_jump_in_supported_source_rows':len(eligible)>=3,'actual_unlabelled_30deg_source_ring_sensitivity':count>=3 and pool>=1.,'exact_source_true_profile_positive_control':er<=1e-7 and frameerr<=1e-10,'actual_native_source_motion_and_duplicate_custody':movement and dup<=1e-8}
  r=st['native_geom_info'];res[name]={'actual_source_sha256':SOURCES[name]['sha'],'actual_owner':SOURCES[name]['target'],'native_geometry':r,'known_native_chart_rail':rail,'actual_interior_candidate_rows':len(dom),'actual_fixed_original_external_rows':4,'actual_material_frame_anchor_count':1,'actual_native_held_subsequent_frame_rows':len(dom)-1,'actual_interior_anisotropy_median':float(np.median(anis)),'actual_interior_anisotropic_rows':int(np.sum(anis>=1.5)),'actual_interor_radius_median_mm':float(np.median(rs)),'source_curvature_normal_nearzero_interior_count':int(np.sum(cur[dom]<1e-6)),'actual_sign_continuous_Frenet_frame_jump_max_deg':float(max(jumps)),'actual_raw_curvature_frame_jump_max_deg':float(max(raw)),'actual_supported_source_jump_rows':len(eligible),'actual_supported_rows_unlabelled_30deg_sensitivity_ge1mm_count':count,'actual_supported_rows_unlabelled_30deg_symmetric_RMS_pooled_mm':pool,'actual_supported_rows_min_30deg_sensitivity_mm':float(min(sensitivity))if sensitivity else None,'actual_source_true_profile_recomposition_error_m':er,'actual_source_frame_orthonormal_error':frameerr,'actual_source_diagnostic_motion':sourceposes,'actual_source_declared_hair_roots':len(roots),'common_frame_input_sha256':sha(packet),'private_evaluator_truth_sha256':sha(truth),'original_subsequent_true_source_frame_in_fit_packet':False,'qualified':all(gates.values()),'gates':{k:bool(v)for k,v in gates.items()},'source_only_qualification_seconds':time.monotonic()-start}
  print(name,json.dumps(res[name],indent=2),flush=True)
 result={'actual_sources':res,'qualified':all(r['qualified']for r in res.values()),'candidate_fit':False,'A_or_B_frame_path_generated':False,'held_camera_capture':False,'subsequent_source_orientation_fit_input':False,'actual_source_only_qualification_seconds':time.monotonic()-t0};dump(D/'qualification.json',result)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('pee');p.add_argument('miry');p.add_argument('out',type=Path);main(p.parse_args())
