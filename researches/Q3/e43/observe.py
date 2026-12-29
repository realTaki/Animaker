"""Source-only exact native phase observer and qualifier; separate fit packet and evaluator truth."""
from native import *
import argparse,time

def transport(T,init):
 N=np.zeros_like(T);N[0]=init/np.linalg.norm(init)
 for i in range(1,len(T)):
  a,b=T[i-1],T[i];v=np.cross(a,b);s=np.linalg.norm(v);c=np.clip(a@b,-1,1)
  if s<1e-10:assert c>0;z=N[i-1]
  else:
   u=v/s;z=N[i-1]*c+np.cross(u,N[i-1])*s+u*(u@N[i-1])*(1-c)
  z=z-(z@b)*b;N[i]=z/np.linalg.norm(z)
 return N,np.cross(T,N)
def reconstruct(C,T,N,B,profile,phi):
 c,s=np.cos(phi)[:,None],np.sin(phi)[:,None];U=profile[:,:,0];V=profile[:,:,1];A=profile[:,:,2]
 return C[:,None,:]+(c*U-s*V)[:,:,None]*N[:,None,:]+(s*U+c*V)[:,:,None]*B[:,None,:]+A[:,:,None]*T[:,None,:]
def nearest_segment(P,Q):
 a=Q;b=np.roll(Q,-1,axis=0);e=b-a;d=P[:,None,:]-a[None,:,:];den=(e*e).sum(1);u=np.divide(np.einsum('qki,ki->qk',d,e),den,out=np.zeros(d.shape[:2]),where=den>1e-30);d-=np.clip(u,0,1)[:,:,None]*e;return np.sqrt(np.sum(d*d,axis=2).min(1))
def halfturn(r):
 z=r*np.array([-1.,-1.,1.]);a=np.linspace(0,1,9)[None,:,None];p=((1-a)*r[:,None,:]+a*np.roll(r,-1,axis=0)[:,None,:]).reshape(-1,3);q=((1-a)*z[:,None,:]+a*np.roll(z,-1,axis=0)[:,None,:]).reshape(-1,3);x=np.r_[nearest_segment(p,z),nearest_segment(q,r)]*1000;return float(np.sqrt(np.mean(x*x))),float(x.max())

def main(src,D):
 t0=time.monotonic();D=Path(D);D.mkdir(exist_ok=True,parents=True);priv=D/'private';priv.mkdir(exist_ok=True,mode=0o700);st=geometry('Miku39s',src);P=st['P4'];t=st['t'];assert P.shape==(42,4,3);m=st['m'];dom=np.arange(2,40);fullC=P.mean(1);d=np.gradient(fullC,t,axis=0);T0=d/np.linalg.norm(d,axis=1)[:,None];T=T0[dom];C=fullC[dom];R=P[dom]-C[:,None,:];ax=np.einsum('nki,ni->nk',R,T);rad=R-ax[:,:,None]*T[:,None,:];med=np.median(np.linalg.norm(rad,axis=2),axis=0);rail=int(np.argmax(med));assert rail==2;radius=np.linalg.norm(rad[:,rail],axis=1);assert np.min(radius)>1e-7
 N,B=transport(T,rad[0,rail]);frame=np.stack([N,B,T],axis=1);frameerr=float(np.max(abs(frame@np.transpose(frame,(0,2,1))-np.eye(3))));assert np.all(np.linalg.det(frame)>0.999999999)
 phi=np.unwrap(np.arctan2(np.einsum('ni,ni->n',rad[:,rail],B),np.einsum('ni,ni->n',rad[:,rail],N)));phi[0]=0.
 U=np.einsum('nki,ni->nk',R,N);V=np.einsum('nki,ni->nk',R,B);cc,ss=np.cos(phi)[:,None],np.sin(phi)[:,None];profile=np.stack([cc*U+ss*V,-ss*U+cc*V,ax],axis=-1);pos=reconstruct(C,T,N,B,profile,phi);roundtrip=float(np.max(abs(pos-P[dom])));assert np.max(abs(profile[:,rail,1]))<1e-12 and np.min(profile[:,rail,0])>0
 sv=np.linalg.svd(profile[:,:,:2],compute_uv=False);anis=sv[:,0]/np.maximum(sv[:,1],1e-15);valid=(radius*1000>=2)&(anis>=1.5);half=np.array([halfturn(z)for z in profile]);unc=half[:,0];umax=half[:,1];pooled=float(np.sqrt(np.mean(unc[valid]**2)))if valid.any()else 0.;asym_count=int(np.sum(valid&(unc>=.5)))
 observed=np.rint(np.linspace(2,len(P)-3,6)).astype(int);assert np.array_equal(observed,[2,9,17,24,32,39]);iy=observed-dom[0];held=np.setdiff1d(dom,observed);assert len(held)==32
 ang=phi[iy];signed=np.mod(ang,2*np.pi);line=np.mod(signed,np.pi);bits=(signed>=np.pi).astype(np.uint8);assert bits[0]==0 and line[0]==0.;delta=np.degrees(np.diff(ang));dense_step=np.degrees(np.diff(phi));
 # Fit packet has known frame, dephased native profile, six exact native measured unoriented lines and common first sign only.
 cp=priv/'common-fit-packet.npz';bp=priv/'B-extra-signed-bits.npz';truth=priv/'evaluator-source-truth.npz';np.savez_compressed(cp,domain_rows=dom,t=t[dom],C=C,T=T,N=N,B=B,phase_free_profile=profile,anchor_rows=observed,anchor_unoriented_line_rad=line,first_signed_phase_rad=np.array(0.));np.savez_compressed(bp,extra_bits=bits[1:],anchor_rows=observed[1:]);np.savez_compressed(truth,true_phase_rad=phi,original_target_P4=P,domain_rows=dom,held_rows=held,qualified_anisotropic=valid,original_source_native_rawids=st['rawids'],original_source_native_rawcoords=st['rawcoords'],original_source_faceids=st['faceids'],target_source_profile_roundtrip_m=np.array(roundtrip))
 # Source-original actual native diagnostic motion readback only; no candidate or held views.
 roots,names,poses=native_poses(m);raw=st['rawids'];g=st['groups'];u,first=np.unique(g,return_index=True);source_pose={};rest=None;dup=0.
 for label,turn in poses.items():
  pp=next(x for x in m.parts(turn=turn)if x.name==st['r']['name']);y=pp.points[raw];y0=pp.points[raw[first]];er=float(np.max(abs(y-y0[np.searchsorted(u,g)])));dup=max(dup,er)
  if label=='rest':rest=y0
  v=np.linalg.norm(y0-rest,axis=1)*1000;source_pose[label]={'actual_source_max_motion_mm':float(v.max()),'source_fraction_motion_ge1mm':float((v>=1).mean()),'actual_native_duplicate_pose_max_m':er}
 motion=any(v['actual_source_max_motion_mm']>=5 and v['source_fraction_motion_ge1mm']>=.2 for k,v in source_pose.items()if k!='rest')
 # Native numerical frame orthogonality and source positive-control decomposition; no A/B predictions or hidden signed reconstruction fit.
 rec=st['native_geom_info'];gates={'native_source_exact_closed_chart_raw_scope':True,'anisotropic_radius_and_rows':int(valid.sum())>=.6*len(dom) and np.median(radius)*1000>=3,'actual_unlabelled_halfturn_asymmetry':asym_count>=8 and pooled>=.5,'actual_dense_phase_continuity_and_sparse_alias_under_bound':float(np.max(abs(dense_step)))<90 and float(np.max(abs(delta)))<180 and float(np.max(abs(delta)))>100 and float(np.ptp(np.degrees(phi)))>=45,'exact_source_frame_profile_positive_control':roundtrip<=1e-7 and frameerr<=1e-10,'source_actual_diagnostic_motion_and_duplicate_custody':motion and dup<=1e-8}
 result={'source_sha256':SOURCES['Miku39s']['sha'],'actual_owner':SOURCES['Miku39s']['target'],'native_geometry':rec,'interior_candidate_rows':len(dom),'fixed_external_native_rows':4,'native_observed_phase_station_count':6,'future_held_phase_station_count':len(held),'same_actual_common_phase_line_observation_count':6,'B_extra_signed_bit_count':5,'selected_native_label_rail':rail,'source_actual_median_projected_rail_radius_mm':float(np.median(radius)*1000),'source_actual_median_transverse_anisotropy':float(np.median(anis)),'source_actual_anisotropic_radius_rows':int(valid.sum()),'actual_valid_unlabelled_halfturn_RMS_mm':pooled,'actual_valid_halfturn_rows_RMS_ge_0p5mm':asym_count,'actual_valid_halfturn_worst_point_to_segment_mm':float(umax[valid].max())if valid.any()else None,'actual_valid_labelled_rail_halfturn_displacement_median_mm':float(np.median(2*radius[valid])*1000)if valid.any()else 0.,'source_true_phase_range_deg':float(np.ptp(np.degrees(phi))),'source_dense_adjacent_phase_max_abs_deg':float(np.max(abs(dense_step))),'source_sparse_observed_adjacent_phase_max_abs_deg':float(np.max(abs(delta))),'source_sparse_observed_adjacent_jumps_abs_gt100_deg':int((abs(delta)>100).sum()),'source_sparse_observed_all_jumps_abs_lt180':bool(np.max(abs(delta))<180),'source_signed_phase_profile_roundtrip_max_m':roundtrip,'source_frame_orthonormal_max_error':frameerr,'actual_source_motion':source_pose,'source_diagnostic_hair_roots':len(roots),'qualified':all(gates.values()),'gates':{k:bool(v)for k,v in gates.items()},'common_fit_packet_sha256':sha(cp),'B_signed_bits_packet_sha256':sha(bp),'private_evaluator_truth_sha256':sha(truth),'held_camera_capture':False,'candidate_fit':False,'original_hidden_signed_phase_in_fit_packet':False,'source_observation_and_qualification_seconds':time.monotonic()-t0}
 dump(D/'qualification.json',result);print(json.dumps(result,indent=2),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('source');p.add_argument('out',type=Path);a=p.parse_args();main(a.source,a.out)
