"""Inspect both real multi-material globe shells in a portable Pilot GLB.

Only exactly equal POSITION triples are welded. The four material primitives
must be in the same local coordinate system and carried by the same parent.
Only the eye shell is addressed (not the lids or render-time behaviour).
"""
import argparse,collections,hashlib,json
from pathlib import Path
import numpy as np
from base.qa.topology_gate import GLB
from base.qa.strict_crossing_gate import exact

def measure(path):
    a=GLB(path);nodes=a.doc['nodes'];parent={c:i for i,v in enumerate(nodes) for c in v.get('children',[])}
    out={'sha256':hashlib.sha256(a.raw).hexdigest(),'eyes':{}}
    for side in ('L','R'):
        ix=[i for i,n in enumerate(nodes) if n.get('extras',{}).get('side')==side and n.get('extras',{}).get('role') in ('Sclera and fixed iris','Globe rear','Scleral rim wall')]
        if len({parent.get(i) for i in ix})!=1 or len(ix)!=4:raise ValueError('Expected two cap and two wall charts in the same parent frame')
        roles=collections.Counter(nodes[i]['extras']['role'] for i in ix)
        if roles!={'Sclera and fixed iris':1,'Globe rear':1,'Scleral rim wall':2}:raise ValueError('Incomplete globe')
        points=[];faces=[];off=0
        for i in ix:
            n=nodes[i]
            if any(k in n for k in ('skin','matrix','rotation','scale','translation')):raise ValueError('Unexpected primitive transform; need a posed/common-frame evaluation')
            if len(a.doc['meshes'][n['mesh']]['primitives'])!=1:raise ValueError('Expected one indexed primitive per material chart')
            mesh=a.sample(n['name'],0);v=np.array(mesh['pos'],float);f=np.array(mesh['idx'],int).reshape(-1,3)
            points.append(v);faces.append(f+off);off+=len(v)
        p,I=np.unique(np.vstack(points),axis=0,return_inverse=True);F=I[np.vstack(faces)]
        e=np.vstack([F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]]);U,K,N=np.unique(np.sort(e,axis=1),axis=0,return_inverse=True,return_counts=True)
        sign=np.bincount(K,weights=np.where(e[:,0]<e[:,1],1,-1))
        t=p[F];normal=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]);V=float((np.einsum('ij,ij->i',t[:,0]-p.mean(0),normal)).sum()/6)
        l={'v':len(p),'e':len(U),'f':len(F),'euler':len(p)-len(U)+len(F),'boundary':int((N==1).sum()),'nonmanifold':int((N>2).sum()),'sameDirection':int(((N==2)&(sign!=0)).sum()),'zeroArea':int((np.linalg.norm(normal,axis=1)==0).sum()),'strictCross':len(exact(p,F,np.ones(len(F),bool))),'signedVolumeMm3':V*1e9}
        out['eyes'][side]=l
    return out
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('asset',type=Path);p.add_argument('--check',action='store_true');a=p.parse_args();r=measure(a.asset);print(json.dumps(r,indent=2))
    if a.check and not all(t['euler']==2 and t['signedVolumeMm3']>0 and all(t[k]==0 for k in ('boundary','nonmanifold','sameDirection','zeroArea','strictCross')) for t in r['eyes'].values()):raise SystemExit(1)
