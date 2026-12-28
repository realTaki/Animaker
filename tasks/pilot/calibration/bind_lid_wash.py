"""Sample the open upper lid's corneal UV rim from a standard Pilot GLB.

The first row of Pilot's 49-column skin strip is its lower free edge, carried
by the same head as the fitted cornea. Both eyes use nose-to-temple UV axes.
The camera is not consulted. This is a resting *paint* guide: moving lights
or blinking do not move the embedded chart. No original image is needed.
"""
from pathlib import Path
import argparse,json
import numpy as np
from base.qa.topology_gate import GLB
STATIONS=(0,4,8,16,24,32,36,40,44,48)
def sample_rim(path,side='L'):
    g=GLB(path);doc=g.doc;nodes=doc['nodes'];parents={c:i for i,n in enumerate(nodes) for c in n.get('children',[])}
    def part(role):
        found=[(i,n) for i,n in enumerate(nodes) if n.get('extras',{}).get('role')==role and n.get('extras',{}).get('side')==side]
        if len(found)!=1:raise ValueError('Ambiguous eye binding: '+role)
        i,n=found[0];items=doc['meshes'][n['mesh']]['primitives']
        if len(items)!=1 or any(k in n for k in ('matrix','translation','rotation','scale','skin')):raise ValueError('Expected one plain primitive in the shared eye frame')
        p=items[0];return np.array(g.values(p['attributes']['POSITION'])),p,parents[i]
    pts,globe,host=part('Sclera and fixed iris');cap,_,h=part('Upper eyelid skin')
    if host!=h or len(cap)!=49*13 or 'TEXCOORD_1' not in globe['attributes']:raise ValueError('Not the expected ocular rest chart')
    uv=np.array(g.values(globe['attributes']['TEXCOORD_1']))
    tri=np.asarray(g.values(globe['indices']),dtype=int).reshape(-1,3)
    # Nearest *surface sample* in the actual neutral projected chart, rather
    # than a nearest vertex. Inside, interpolate exactly. Outside use the
    # closest point on a triangle edge, never extrapolate a distant face.
    V=pts[tri];A=V[:,0,:2];B=V[:,1,:2];C=V[:,2,:2];ab=B-A;ac=C-A
    cross=lambda a,b:a[:,0]*b[:,1]-a[:,1]*b[:,0]
    den=cross(ab,ac);valid=abs(den)>1e-13;den=np.where(valid,den,1)
    out=[]
    for k in STATIONS:
        x=cap[k,:2];u=cross(x-A,ac)/den;v=cross(ab,x-A)/den;w=np.column_stack((1-u-v,u,v))
        inside=np.where(valid&(w.min(axis=1)>=-1e-7))[0]
        if len(inside): idx=inside[np.argmin(abs((V[inside,:,2]*w[inside]).sum(axis=1)-cap[k,2]))];b=w[idx];dist=0.
        else:
            candidates=[]
            for s,t in [(0,1),(1,2),(2,0)]:
                d=V[:,t,:2]-V[:,s,:2];f=np.clip(((x-V[:,s,:2])*d).sum(axis=1)/np.maximum((d*d).sum(axis=1),1e-15),0,1)
                dst=np.linalg.norm(x-V[:,s,:2]-f[:,None]*d,axis=1);i=int(np.argmin(dst));b0=np.zeros(3);b0[s]=1-f[i];b0[t]=f[i];candidates.append((dst[i],i,b0))
            dist,idx,b=min(candidates,key=lambda c:c[0])
        if dist>.0015:raise ValueError('Upper lid outside corneal chart at station '+str(k))
        out.append((uv[tri[idx]]*b[:,None]).sum(axis=0).tolist())
    if not np.all(np.diff(np.array(out)[:,0])>0):raise ValueError('Lid guide is not a single-valued optical chart')
    return np.round(out,4).tolist()
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('glb',type=Path);p.add_argument('--side',choices=['L','R'],default='L');a=p.parse_args();print(json.dumps(sample_rim(a.glb,a.side)))
