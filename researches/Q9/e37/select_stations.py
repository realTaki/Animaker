"""Fixed source-only paired grid station selection, no held input."""
import numpy as np
def station_indices(P,W,axis,count,mode):
    """P shape [2,row,col,3] native outer/inner, W actual global slot-summed weights.
    A max exterior position interpolation residual. B adds inner/gap and paired weight differential.
    Both endpoints retained; same deterministic greedy insertion, tie lower grid index.
    """
    assert P.shape[:3]==W.shape[:3]and P.shape[0]==2 and axis in [1,2] and mode in ['A','B']
    p=np.moveaxis(P,axis,1);w=np.moveaxis(W,axis,1);length=p.shape[1]
    chosen=[0,length-1]
    for _ in range(count-1):
        best=None
        for lo,hi in zip(chosen[:-1],chosen[1:]):
            for i in range(lo+1,hi):
                t=(i-lo)/(hi-lo);dp=p[:,i]-((1-t)*p[:,lo]+t*p[:,hi]);outer=np.linalg.norm(dp[0],axis=-1)
                if mode=='A':score=float(np.max(outer))
                else:
                    inner=np.linalg.norm(dp[1],axis=-1)
                    gap=np.linalg.norm(dp[0]-dp[1],axis=-1)
                    dw=w[:,i]-((1-t)*w[:,lo]+t*w[:,hi])
                    diff=np.abs(dw[0]-dw[1]).sum(axis=-1)
                    score=float(np.max(np.maximum(outer,inner)+3*gap+.025*diff))
                k=(score,-i)
                if best is None or k>best[0]:best=(k,i)
        assert best is not None
        chosen.append(best[1]);chosen.sort()
    assert len(chosen)==count+1 and chosen[0]==0 and chosen[-1]==length-1
    return np.array(chosen)
