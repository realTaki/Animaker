"""Exact upstream field.hull+clean with only verified real training frames and estimated cloud."""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
import sys,time,json,hashlib,multiprocessing
from pathlib import Path
D0=Path(__file__).resolve().parent;U=Path(sys.argv[1]);sys.path.insert(0,str(U/'scripts'));os.environ['HAIR_PROJECT']=str(D0/'fit-input')
from base import *
import field
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
if __name__=='__main__':
 multiprocessing.set_start_method('fork')
 # Actual original foreground cue vs independently known visible owner, descriptive prior to field use.
 M=np.load(R+'work/masks.npy',mmap_mode='r');F=frames();ious=[]
 for k in range(NF):
  a=fg(F[k]);b=M[k]>0;ious.append(float((a&b).sum()/(a|b).sum()))
 t=time.monotonic();field.hull();s=time.monotonic()-t;t=time.monotonic();field.clean();dt=time.monotonic()-t
 h=np.load(R+'work/hull.npy');z=np.load(R+'work/hair.npz')
 out={'foreground_mean_IoU':float(np.mean(ious)),'foreground_min_IoU':min(ious),'hull_seconds':s,'clean_seconds':dt,'hull_shape':list(h.shape),'hull_sha':sha(R+'work/hull.npy'),'estimated_hair_cloud_sha':sha(R+'work/hair.npz'),'cleaned_cloud_points':len(z['P']),'actual_cloud_input_sha':sha(R+'work/cloud.npz'),'scope':'Exact pinned upstream code, only source-observed estimated visual hull and ray cloud; no source geometry/held data.'}
 (D0/'field-receipt-private.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n');print(out,flush=True);assert len(z['P'])>=300,'too few actual qualified cloud points; no candidate'
