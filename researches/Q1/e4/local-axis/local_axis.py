"""Canonical discrete antipodal pairing; common grid/rule for all three arms."""
import numpy as np
from confidence_core import S

def support(m,yaw):
    if m.shape!=(S,S) or m.dtype!=bool:raise ValueError('expected Boolean mask on common grid')
    v=np.arange(S)+.5-S/2
    xx,zz=np.meshgrid(v,v,indexing='ij')
    y=np.floor(S/2-v).astype(int)
    a=np.deg2rad(yaw);x=np.floor(S/2+xx*np.cos(a)+zz*np.sin(a)).astype(int)
    valid=(x>=0)&(x<S)
    return m[y[None,:,None],np.clip(x,0,S-1)[:,None,:]] & valid[:,None,:]

def reconstruct(masks):
    if len(masks)!=8:raise ValueError('eight ordered nominal masks')
    count=np.zeros((S,S,S),np.uint8);axis_ok=np.ones((S,S,S),bool)
    diag=[]
    for i in range(4):
        a=masks[i];b=masks[i+4][:,::-1]
        pa=support(a,i*45);pb=support(b,i*45)
        count+=pa.astype(np.uint8);count+=pb.astype(np.uint8)
        axis_ok&=pa|pb
        diag.append({'axis':i*45,'agree_fg':int((a&b).sum()),'disagree':int((a^b).sum()),
                     'union':int((a|b).sum()),'agree_bg':int((~a&~b).sum())})
    strict=count==8;uniform=count>=6;local=uniform&axis_ok
    assert not np.any(strict&~local) and not np.any(local&~uniform)
    return {'strict':strict,'uniform75':uniform,'local75':local},diag
