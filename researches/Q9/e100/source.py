"""Actual posterior ankle source, same verified E99 CC0 original; one shared source only."""
import sys,hashlib,json
from pathlib import Path
import numpy as np
BASE=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(BASE))
from common import sha,emit,normal,ray_first,topology,overlap
from glb import export_glb,read_glb

def read_actual_source():
    q=BASE/'input/native-geometry.npz'
    lin=json.loads((BASE/'input/input-lineage.json').read_text())
    assert sha(q)==lin['transferred_npz_sha256']=='d5163e1f388c6b609c994f09ec5a922dc55c5ed476d3e0a5df7a7ec2b925b570'
    with np.load(q,allow_pickle=False) as z:
        for k,r in lin['exact_original_arrays'].items():
            a=z[k]
            assert list(a.shape)==r['shape'] and str(a.dtype)==r['dtype'] and hashlib.sha256(a.tobytes()).hexdigest()==r['sha256']
        j=np.where(z['joints']=='Foot_L')[0];assert len(j)==1
        C=z['bind'][j[0],:3,3].copy()
        # Proper rotation: looking from behind, local x=-world x, y=world y, z=-world z.
        P=1000*(z['P']-C)*np.array([-1,1,-1]); F=z['F'].copy()
        owner=(z['P'][F,0]>0).all(1)  # exact geometric left limb isolation; not automatic semantic segmentation
    return C,P,F,owner

def design(xy):
    u=np.asarray(xy)[:,0]/15;v=(np.asarray(xy)[:,1]-20)/45
    return np.c_[np.ones(len(u)),v,v*v,v**3,v**4,u,u*u,u*v,u*u*v]

def side_outline(T,ys):
    """Actual source side silhouette posterior endpoint at each fixed horizontal plane,
    max projected z over all exact left-source triangle/plane intersections.
    No sampling of training or held ray depths for allocation.
    """
    values=[]
    for y in ys:
        pts=[]
        for t in T[(T[:,:,1].min(1)<=y)&(T[:,:,1].max(1)>=y)]:
            for a,b in zip(t,np.roll(t,-1,axis=0)):
                if abs(b[1]-a[1])<1e-10:
                    if abs(y-a[1])<1e-10:pts.extend([a[2],b[2]])
                else:
                    s=(y-a[1])/(b[1]-a[1])
                    if 0<=s<=1:pts.append(a[2]+s*(b[2]-a[2]))
        assert pts
        values.append(float(max(pts)))
    return np.array(values)
