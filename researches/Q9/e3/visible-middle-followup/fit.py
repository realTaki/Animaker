"""Two exact known attachment rails + end sections vs extra observed curved guide."""
import json,time,hashlib
from pathlib import Path
import numpy as np
from scipy.interpolate import CubicSpline
D=Path(__file__).resolve().parent
def main():
 a=np.load(D/'private/fit-input.npz');assert set(a.files)=={'left','right','end0','end1','observed_middle'}
 L,R,E0,E1,M=(a[k]for k in ('left','right','end0','end1','observed_middle'));v=np.linspace(0,1,len(L))[:,None,None];u=np.linspace(0,1,len(E0))[None,:,None]
 t=time.perf_counter();A=L[:,None,:]*(1-u)+R[:,None,:]*u
 chordStart=A[0].copy();chordEnd=A[-1].copy();A+=(1-v)*(E0-chordStart)[None]+v*(E1-chordEnd)[None]
 # Exact native attachment rows, not reconstructed from hidden source interior.
 A[:,0]=L;A[:,-1]=R;A[0]=E0;A[-1]=E1;ta=time.perf_counter()-t
 t=time.perf_counter();res=M-A[:,8];res[0]=0;res[-1]=0;curve=CubicSpline(v[:,0,0],res,axis=0,bc_type='natural');B=A+4*u*(1-u)*curve(v[:,0,0])[:,None,:]
 B[:,0]=L;B[:,-1]=R;B[0]=E0;B[-1]=E1;tb=time.perf_counter()-t
 assert all(np.array_equal(A[x],B[x])for x in (0,-1))and np.array_equal(A[:,0],B[:,0])and np.array_equal(A[:,-1],B[:,-1])
 for k,P in [('A',A),('B',B)]:np.savez_compressed(D/'private'/f'{k}-patch.npz',P=P)
 q={'A_method':'Strong Coons transfinite patch: ruled across two exact fixed longitudinal native attachment borders plus exact known two full end rings (shared with B).','B_method':'A plus natural cubic axial visible center residual (evaluated at the native knots) and quadratic 4u(1-u) cross-profile; endpoints/cuffs exact, 13 actual nonboundary center controls. No true interior P supplied; middle estimated from actual visible quantized camera marks.','A_fit_elapsed_s':ta,'B_extra_fit_elapsed_s':tb,'known_exact_boundary_V':60,'B_independent_middle_V':13,'B_added_visible_2D_marks':59,'A_patch_sha256':hashlib.sha256((D/'private/A-patch.npz').read_bytes()).hexdigest(),'B_patch_sha256':hashlib.sha256((D/'private/B-patch.npz').read_bytes()).hexdigest()}
 (D/'fit-receipt.json').write_text(json.dumps(q,indent=2)+'\n')
if __name__=='__main__':main()
