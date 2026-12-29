"""Same strict_gate exact pairs; radius-binned conservative KD broadphase.
Private engineering/source qualification only. No changed predicates or tolerances.
"""
import numpy as np
from scipy.spatial import cKDTree
from strict_crossing_gate import penetrating
EPS=1e-12
def fields(P,F):
    t=P[F];c=t.mean(1);r=np.linalg.norm(t-c[:,None],axis=2).max(1)
    return t,c,r,t.min(1),t.max(1)
def batches(P,F,chosen,otherP=None,otherF=None,chosenB=None,block=256):
    """Yield exact same conservative candidate pair IDs before penetrating.
    Self: either face selected, shared-index excludes same source faces.
    Cross: one selected face in A and B and no shared-index skip across owners.
    """
    selfmode=otherP is None
    Ta,ca,ra,la,ha=fields(P,F)
    if selfmode:
        Tb,cb,rb,lb,hb=Ta,ca,ra,la,ha
        B=np.arange(len(F),dtype=int);F_B=F
    else:
        Tb,cb,rb,lb,hb=fields(otherP,otherF)
        B=np.flatnonzero(chosenB) if chosenB is not None else np.arange(len(otherF),dtype=int);F_B=otherF
    A=np.flatnonzero(chosen)
    # Each bucket max actual circum-radius is used as conservative query bound.
    # Zero radius in a separate bucket; tree still includes actual zero area faces.
    binid=np.floor(np.log2(np.maximum(rb[B],2.**-102))).astype(int)
    for k in np.unique(binid):
        js=B[binid==k];tree=cKDTree(cb[js]);R=float(rb[js].max())
        for start in range(0,len(A),block):
            rows=A[start:start+block];q=tree.query_ball_point(ca[rows],ra[rows]+R+EPS,return_sorted=False)
            count=np.fromiter(map(len,q),dtype=np.int64,count=len(rows))
            if not count.sum():continue
            ia=np.repeat(rows,count);ib=js[np.concatenate(q).astype(int)]
            if selfmode:
                # Keep only one directional enumeration for pairs of selected faces.
                keep=(ia!=ib)&(~chosen[ib]|(ia<ib));ia=ia[keep];ib=ib[keep]
                if not len(ia):continue
            # Same exact source base scalar candidate AABB/sphere/shared-index predicates.
            good=(np.linalg.norm(ca[ia]-cb[ib],axis=1)<=ra[ia]+rb[ib]+EPS)
            good &= ((hb[ib]>=la[ia])&(lb[ib]<=ha[ia])).all(1)
            if selfmode:good &= ~(F[ia,:,None]==F_B[ib,None,:]).any(axis=(1,2))
            i,j=ia[good],ib[good]
            if not len(i):continue
            if selfmode:yield np.column_stack((np.minimum(i,j),np.maximum(i,j)))
            else:yield np.column_stack((i,j))
def collect(P,F,chosen,otherP=None,otherF=None,chosenB=None,proper=False):
    Ta=P[F];Tb=Ta if otherP is None else otherP[otherF];ret=[]
    for pair in batches(P,F,chosen,otherP,otherF,chosenB):
        if proper:
            a,b=Ta[pair[:,0]],Tb[pair[:,1]]
            pair=pair[penetrating(a,b)|penetrating(b,a)]
        if len(pair):ret.append(pair)
    return np.unique(np.concatenate(ret),axis=0) if ret else np.empty((0,2),int)
def exact_batch(P,F,chosen):
    return collect(P,F,chosen,proper=True)
def cross_batch(P,F,Q,G,*,selected_a,selected_b):
    return collect(P,F,selected_a,Q,G,selected_b,proper=True)
