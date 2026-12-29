"""Native source metadata time plan (no geometry, no candidate fit)."""
from compose_native import LOW,UP
import numpy as np
NEW='e88_portable_run_guard_layer'
def plan(keys,P,U):
    src=[(c,j,float(c*P+t))for c in range(int(U//P)+1)for j,t in enumerate(keys[:-1])if c*P+t<U]
    times=np.array([r[2]for r in src]+[U],dtype='<f4')
    assert np.all(np.diff(times)>0) and times[-1]==np.float32(U)
    return src,times
def held(P,U):
    return [{'label':k,'time':float(t),'actual_lower_time':float(t%P)}for k,t in [
        ('first_interior',.137),('wrap1_before',P-.003),('wrap1_exact',P),('wrap1_after',P+.003),
        ('wrap2_before',2*P-.003),('wrap2_exact',2*P),('wrap2_after',2*P+.003),
        ('final_partial_interpolated',U-.047),('overlay_exact_end',U)]]
