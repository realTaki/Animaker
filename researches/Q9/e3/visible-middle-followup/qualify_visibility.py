"""Actual calibrated source rays and observable guide marks, no candidate."""
import sys,json,ctypes as C,numpy as np
from pathlib import Path
D=Path(__file__).resolve().parent
sys.path.insert(0,'${ANIMAKE_CC0_SOURCE_ROOT}')
from donor_probe import patch_assets,mesh_data
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
S=768;span=.36;center=np.array([.341,1.122,-.006])
ANGLES=[-100,-60,0,60,100]
def ptr(x):return C.c_void_p(x.ctypes.data)
def project(p,theta):
 a=np.deg2rad(theta);near=np.array([0,np.sin(a),np.cos(a)]);right=np.array([1.,0,0]);up=np.cross(near,right);B=np.stack([right,up,near],axis=1)
 x=(p-center)@B;x[:,:2]*=S/span;x[:,1]*=-1;x[:,:2]+=S/2
 return np.ascontiguousarray(x),B
def main():
 lib=C.CDLL('${ANIMAKE_RASTER_BUILD_ROOT}/raster.so');lib.visibility.argtypes=[C.c_int,C.c_void_p,C.c_void_p,C.c_int,C.c_void_p,C.c_int,C.c_double,C.c_void_p]
 d=mesh_data(patch_assets()[0]['PC_akane.fbx']);a=d['C_armcover'];grid=np.load(D/'private-patch-grid.npz')['grid']
 # Full actual relevant native source garment, physical body, inner layer and adjacent jacket. Nothing else in this source physically projects to the sleeve except perhaps accessory/hair; include all actual original meshes for visibility.
 # Actual default morph neutral, no source geometry regeneration. Treat all faces as opaque conservative.
 P=[];F=[];o=0
 for name,g in d.items():P.append(g['P']);F.append(g['T']+o);o+=len(g['P'])
 P=np.concatenate(P);F=np.ascontiguousarray(np.vstack(F),'i4');Q=a['P'][grid[:,[0,8,16]]].reshape(-1,3)
 rows=[];seen=np.zeros((len(Q),len(ANGLES)),bool)
 for j,ang in enumerate(ANGLES):
  x,B=project(P,ang);q,_=project(Q,ang);vis=np.zeros(len(q),'u1');lib.visibility(S,ptr(x),ptr(F),len(F),ptr(q),len(q),.0003,ptr(vis));seen[:,j]=vis>0
  rows.append({'yaw_about_arm_X_deg':ang,'visible_count_per_rail':vis.reshape(15,3).sum(0).tolist()})
  print(ang,'actual visible lower/mid/upper',rows[-1]['visible_count_per_rail'])
 # Require 2 visible views with useful ≥30° angle; train observation points quantized nearest pixel.
 obs=[];xyz=[]
 for k,point in enumerate(Q):
  vi=np.flatnonzero(seen[k]);angs=[ANGLES[v]for v in vi];valid=len(vi)>=2 and max(abs(a-b)for a in angs for b in angs)>=30
  marks=[]
  for v in vi:
   q,B=project(point[None],ANGLES[v]);marks.append({'angle':ANGLES[v],'xy':np.round(q[0,:2]).astype(int).tolist()})
  if valid:
   # exact fixed camera linear projection; quantized observations, no source positions to fit.
   M=[];y=[]
   for m in marks:
    _,B=project(np.zeros((1,3)),m['angle']);xy=np.array(m['xy']);M+= [B[:,0],B[:,1]];y+= [(xy[0]-S/2)*span/S+B[:,0]@center,-(xy[1]-S/2)*span/S+B[:,1]@center]
   M=np.array(M);y=np.array(y);p,res,rank,sing=np.linalg.lstsq(M,y,rcond=None);err=float(np.linalg.norm(point-p)*1000);reproj=[]
   for m in marks:
    z,_=project(p[None],m['angle']);reproj.append(np.linalg.norm(z[0,:2]-m['xy']))
   xyz.append(p);cond=float(sing[0]/sing[-1]);rp=float(np.sqrt(np.mean(np.array(reproj)**2)))
  else:xyz.append(np.full(3,np.nan));err=None;cond=None;rp=None
  obs.append({'axial_row':k//3,'rail':['lower','middle','upper'][k%3],'visible_count':len(vi),'eligible':bool(valid),'manual_oracle_visible_2D_marks':marks,'eval_only_3D_error_mm':err,'condition':cond,'reprojection_rms_px':rp})
 out={'camera_type':'calibrated known orthographic source-native render; same source visibility not automatic detector; opaque full source context conservative, actual marker occlusion ray depth tolerance 0.3mm; 1px quantized oracle visible annotations','camera_center_m':center.tolist(),'span_m':span,'resolution_px':S,'angles_deg':ANGLES,'view_visible_counts':rows,'observed':obs,'eligible_by_rail':{nom:sum(r['eligible']for r in obs if r['rail']==nom)for nom in ['lower','middle','upper']}}
 print(out['eligible_by_rail']);print('middle actual max error',[r['eval_only_3D_error_mm']for r in obs if r['rail']=='middle'])
 (D/'visibility-qualification.json').write_text(json.dumps(out,indent=2)+'\n');np.savez_compressed(D/'private-observed-rails.npz',estimated=np.array(xyz).reshape(15,3,3),eligible=np.array([r['eligible']for r in obs]).reshape(15,3))
if __name__=='__main__':main()
