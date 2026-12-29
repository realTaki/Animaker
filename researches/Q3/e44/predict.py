"""Pure frame-family generation. Loads explicitly allowed common input only; no original source/evaluator truth."""
import numpy as np,json,hashlib,time,argparse
from pathlib import Path

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def transport(v,a,b):
 u=np.cross(a,b);s=np.linalg.norm(u);c=np.clip(a@b,-1,1)
 if s<1e-12:
  if c<=0:raise ValueError('antiparallel adjacent tangents')
  z=v.copy()
 else:
  u/=s;z=v*c+np.cross(u,v)*s+u*(u@v)*(1-c)
 z-=b*(z@b);return z/np.linalg.norm(z)
def frames(T,D,N0,arm):
 n=len(T);out=np.zeros_like(T);count=0;signs=0
 if arm=='B':
  out[0]=N0
  for i in range(1,n):out[i]=transport(out[i-1],T[i-1],T[i])
  alpha=None
 else:
  assert arm=='A';F=np.zeros_like(T);L=np.linalg.norm(D,axis=1)
  if L[0]<1e-6:F[0]=N0;count+=1
  else:F[0]=D[0]/L[0]
  G0=np.cross(T[0],F[0]);alpha=float(np.arctan2(N0@G0,N0@F[0]));
  for i in range(1,n):
   prev=transport(F[i-1],T[i-1],T[i]);v=D[i]
   if L[i]<1e-6:F[i]=prev;count+=1
   else:
    a=v/L[i];flip=bool(a@prev<0);signs+=flip;F[i]=(-a if flip else a)
  G=np.cross(T,F);out=np.cos(alpha)*F+np.sin(alpha)*G;assert np.max(abs(out[0]-N0))<1e-10;out[0]=N0
 B=np.cross(T,out);u=np.stack([out,B,T],axis=1);assert np.max(abs(u@u.transpose(0,2,1)-np.eye(3)))<1e-9 and np.min(np.linalg.det(u))>.99999999
 return out,B,{'nearzero_curvature_fallback_count':count,'curvature_sign_continuity_flips':int(signs),'one_constant_initial_offset_deg':None if alpha is None else float(np.degrees(alpha))}

def main(args):
 p=Path(args.packet);assert sha(p)==args.expected_sha;z=np.load(p);allowed={'domain_rows','known_arc_t','known_centerline','known_tangent','known_curvature_vector','phase_free_profile','first_signed_rail_anchor'};assert set(z.files)==allowed
 rows=z['domain_rows'];C=z['known_centerline'];T=z['known_tangent'];D=z['known_curvature_vector'];pr=z['phase_free_profile'];N0=z['first_signed_rail_anchor'];assert len(rows)==len(C)==len(T)==len(D)==len(pr) and pr.shape[1:]==(3,3) and np.all(np.diff(rows)==1) and abs(np.linalg.norm(N0)-1)<1e-10
 start=time.monotonic();N,B,rec=frames(T,D,N0,args.arm);P=C[:,None,:]+pr[:,:,0,None]*N[:,None,:]+pr[:,:,1,None]*B[:,None,:]+pr[:,:,2,None]*T[:,None,:];assert np.isfinite(P).all();elapsed=time.monotonic()-start
 out=Path(args.output);out.parent.mkdir(exist_ok=True,parents=True);np.savez_compressed(out,domain_rows=rows,predicted_N=N,predicted_B=B,predicted_native_interior_P=P)
 rec.update({'arm':args.arm,'common_source_input_sha256':sha(p),'prediction_sha256':sha(out),'interior_rows':len(rows),'rails':3,'actual_signed_initial_anchor_count':1,'exact_initial_frame_anchor_error':float(np.max(abs(N[0]-N0))),'source_input_only_frame_and_shape_elapsed_s':elapsed,'original_source_or_evaluator_truth_loaded':False});out.with_suffix('.json').write_text(json.dumps(rec,indent=2,allow_nan=False)+'\n');print(rec,flush=True)
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('packet');a.add_argument('expected_sha');a.add_argument('arm',choices=['A','B']);a.add_argument('output');main(a.parse_args())
