"""Unknown-centerline method: only two actual independently sampled rail arrays, fixed41 station curve."""
import numpy as np
from rail_ops import arc,interp,plane_root_counts,B,DEDUP,timed
N=41;IT=4;TS=np.linspace(0,1,N)
def common(rails):
 assert rails.shape==(2,B,3) and np.isfinite(rails).all();assert all(np.min(np.linalg.norm(np.diff(p,axis=0),axis=1))>1e-10 for p in rails)
 s=np.column_stack([TS,TS]);pair=np.stack([interp(p,TS)for p in rails],axis=1);return pair,s

def center(pair):
 C=pair.mean(1);e=np.linalg.norm(np.diff(C,axis=0),axis=1);assert np.isfinite(C).all() and np.min(e)>=1e-6;t,L=arc(C);T=np.gradient(C,t,axis=0,edge_order=2);n=np.linalg.norm(T,axis=1);assert np.min(n)>1e-8;T/=n[:,None];return C,t,T,L

def current_planes(rails,pair):
 C,t,T,L=center(pair);off=pair[1:-1]-C[1:-1,None];ax=(off*T[1:-1,None]).sum(-1);width=np.linalg.norm(pair[1:-1,1]-pair[1:-1,0],axis=1)
 s=np.full((N,2),np.nan);s[0]=0.;s[-1]=1.;local_counts=np.zeros((N-2,2),int);global_counts=local_counts.copy();flat=np.zeros_like(local_counts,bool)
 for i in range(1,N-1):
  for j,p in enumerate(rails):
   local,gn,lf=plane_root_counts((p-C[i])@T[i],float(t[i]));local_counts[i-1,j]=len(local);global_counts[i-1,j]=gn;flat[i-1,j]=lf
   if len(local)==1 and not lf:s[i,j]=local[0]
 valid=np.isfinite(s[1:-1]).all(1);mono=bool(valid.all() and np.all(np.diff(s,axis=0)>DEDUP));summary={'interior_rows':N-2,'joint_unique_rows':int(valid.sum()),'joint_unique_fraction':float(valid.mean()),'monotonic_all_with_anchors':mono,'local_zero_root_count':int((local_counts==0).sum()),'local_multiple_roots_count':int((local_counts>1).sum()),'local_flat_count':int(flat.sum()),'whole_polyline_multiple_roots_count':int((global_counts>1).sum()),'observed_current_plane_axial_RMS_mm':float(np.sqrt(np.mean(ax**2))*1000),'observed_current_chord_median_mm':float(np.median(width)*1000),'estimated_C_arc_mm':float(L*1000)};return s,summary

def qualify(rails):
 pair,_=common(rails)
 try:_,h=current_planes(rails,pair);safe=True
 except (ValueError,AssertionError):
  safe=False;h={'interior_rows':N-2,'joint_unique_rows':0,'joint_unique_fraction':0.,'monotonic_all_with_anchors':False,'observed_current_plane_axial_RMS_mm':None,'observed_current_chord_median_mm':None,'estimated_C_arc_mm':None}
 g={'initial_C_finite_segments':safe,'input_axial_RMS_ge2mm':safe and h['observed_current_plane_axial_RMS_mm']>=2,'input_chord_width_ge4mm':safe and h['observed_current_chord_median_mm']>=4,'all39_initial_unique_and_monotonic':safe and h['joint_unique_rows']==39 and h['monotonic_all_with_anchors']};return {**h,'gates':g,'passed':all(g.values())}

def predict(rails,arm):
 pair,s=common(rails);C,*_=center(pair);trajectory=[];abstain_reason=None
 if arm=='A':return dict(pair=pair,s=s,C=C,valid=True,trajectory=trajectory,abstain_reason=None)
 assert arm=='B';
 for k in range(IT):
  try:sn,h=current_planes(rails,pair)
  except (AssertionError,ValueError):abstain_reason='current guide finite/nonzero tangent/segment guard';break
  h={'iteration':k+1,**h}
  if not h['monotonic_all_with_anchors']:
   trajectory.append(h);abstain_reason='nonunique or nonmonotonic rail support';break
  nxt=np.stack([interp(p,sn[:,j])for j,p in enumerate(rails)],axis=1)
  try:cn,_,_,_=center(nxt)
  except (AssertionError,ValueError):trajectory.append(h);abstain_reason='next midpoint guide degeneracy guard';break
  v=np.linalg.norm(cn-C,axis=1)*1000;h.update({'actual_center_step_RMS_mm':float(np.sqrt(np.mean(v**2))),'actual_center_step_max_mm':float(v.max())});trajectory.append(h);pair,s,C=nxt,sn,cn
 if abstain_reason is not None:return dict(pair=np.full((N,2,3),np.nan),s=np.full((N,2),np.nan),C=np.full((N,3),np.nan),valid=False,trajectory=trajectory,abstain_reason=abstain_reason)
 assert len(trajectory)==IT;return dict(pair=pair,s=s,C=C,valid=True,trajectory=trajectory,abstain_reason=None)
