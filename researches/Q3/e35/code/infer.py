"""One-shot pixel-axis estimates from observed native RGB and visible owner masks only."""
import numpy as np
from PIL import Image
from pathlib import Path
import argparse,time,hashlib,json
from observation import parts
from camera_roster import HELD
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def solve(rgb,own):
 # Common observations, per-arm fixed geometry/pigment signal. Signless angles modulo pi.
 lum,xx,yy,xy,energy,coh,fields=parts(rgb,own)
 o,safe,d,ax,ay,va,vb=next(f for f in fields if f[0]==2)
 A=np.full(own.shape,np.nan,dtype=np.float64);B=A.copy()
 t=time.monotonic()
 A[va]=np.mod(np.arctan2(ay[va],ax[va])+np.pi/2,np.pi)
 dtA=time.monotonic()-t;t=time.monotonic()
 # Dominant eigenvector gradient angle theta = 1/2 atan2(2Jxy,Jxx-Jyy).
 # Isophote tangent is lower-eigenvalue line, orthogonal to gradient.
 B[vb]=np.mod(.5*np.arctan2(2*xy[vb],xx[vb]-yy[vb])+np.pi/2,np.pi)
 dtB=time.monotonic()-t
 return A,B,va,vb,safe,dtA,dtB
def main(observed,out):
 D=Path(observed);O=Path(out);O.mkdir(parents=True,exist_ok=True);r=json.loads((D/'receipt.json').read_text());assert r['split']=='held' and [tuple(v['yaw_pitch'])for v in r['views']]==list(HELD);rows=[]
 for j,v in enumerate(r['views']):
  t=time.monotonic();pf=D/f'v{j}-rgb.png';pm=D/f'v{j}-owners.png';assert sha(pf)==v['rgb_sha256']and sha(pm)==v['mask_sha256'];rgb=np.array(Image.open(pf));own=np.array(Image.open(pm))
  A,B,va,vb,safe,dtA,dtB=solve(rgb,own);assert np.array_equal(np.isfinite(A),va) and np.array_equal(np.isfinite(B),vb) and not(np.any(va&~safe)or np.any(vb&~safe))
  path=O/f'v{j}-prediction.npz';np.savez_compressed(path,A=A,B=B,A_valid=va,B_valid=vb,safe=safe)
  rows.append({'view':j,'yaw_pitch':v['yaw_pitch'],'input_rgb_sha256':v['rgb_sha256'],'input_mask_sha256':v['mask_sha256'],'prediction_sha256':sha(path),'safe_px':int(safe.sum()),'A_valid':int(va.sum()),'B_valid':int(vb.sum()),'shared':int((va&vb).sum()),'elapsed_total_observation_and_prediction_s':time.monotonic()-t,'A_axis_only_s':dtA,'B_axis_only_s':dtB})
  print(rows[-1],flush=True)
 (O/'receipt.json').write_text(json.dumps({'source_observation_receipt_sha256':sha(D/'receipt.json'),'held_input_geometry_or_UV_used':False,'per_view':rows},indent=2)+'\n')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('observed');p.add_argument('out');a=p.parse_args();main(a.observed,a.out)
