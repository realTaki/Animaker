"""Native authored key selection; no held inputs are accepted by either policy."""
import numpy as np
import heapq
def interpolate(t,t0,t1,v0,v1,rotation):
    ts=np.asarray(t,float);f=((ts-t0)/(t1-t0))[:,None]
    a=np.asarray(v0,float);b=np.asarray(v1,float)
    if not rotation:return a+f*(b-a)
    a=a/np.linalg.norm(a);b=b/np.linalg.norm(b);dot=float(a@b)
    if dot<0:b=-b;dot=-dot
    dot=np.clip(dot,-1,1)
    if dot>1-1e-9:q=a+f*(b-a)
    else:
        w=np.arccos(dot);q=(np.sin((1-f)*w)*a+np.sin(f*w)*b)/np.sin(w)
    return q/np.linalg.norm(q,axis=1,keepdims=True)
def error(v,hat,rotation):
    v=np.asarray(v,float);hat=np.asarray(hat,float)
    if rotation:
        v=v/np.linalg.norm(v,axis=1,keepdims=True);hat=hat/np.linalg.norm(hat,axis=1,keepdims=True)
        # Antipodal representations indicate the same orientation. atan2
        # vector chord avoids acos precision loss near zero angular error.
        d=np.where((v*hat).sum(1,keepdims=True)<0,-hat,hat)
        return 4*np.arctan2(np.linalg.norm(v-d,axis=1),np.linalg.norm(v+d,axis=1))
    return np.linalg.norm(v-hat,axis=1)
def uniform_indices(n,k):
    assert 2<=k<=n
    q=np.floor(np.linspace(0,n-1,k)+.5).astype(int);assert len(np.unique(q))==k and q[0]==0 and q[-1]==n-1
    return q
def greedy_indices(t,v,k,rotation):
    t=np.asarray(t,float).ravel();v=np.asarray(v,float);n=len(t)
    assert len(v)==n and 2<=k<=n and np.all(np.diff(t)>0)
    chosen={0,n-1};queue=[]
    def add(a,b):
        if b-a<=1:return
        x=np.arange(a+1,b);h=interpolate(t[x],t[a],t[b],v[a],v[b],rotation)
        e=error(v[x],h,rotation);i=int(np.argmax(e));heapq.heappush(queue,(-float(e[i]),int(x[i]),a,b))
    add(0,n-1)
    while len(chosen)<k:
        _,i,a,b=heapq.heappop(queue);assert a<i<b and i not in chosen
        chosen.add(i);add(a,i);add(i,b)
    return np.array(sorted(chosen),int)
