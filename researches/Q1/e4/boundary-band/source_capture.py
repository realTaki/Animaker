"""Exact source isolation and double-sided orthographic matte capture."""
from pathlib import Path
import json,hashlib,os
import numpy as np
from PIL import Image
from confidence_core import basis
ROOT=Path(os.environ['ANIMAKER_BARBARA_SOURCE_DIR'])
D=Path(__file__).resolve().parent; SIZE=400
TRAIN=[(45*i,0) for i in range(8)]
HELD=[(22.5,0),(67.5,18),(112.5,0),(157.5,-18),(202.5,0),(247.5,-18),(292.5,0),(337.5,18)]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def source():
    a=json.loads((ROOT/'private-geometry-arrays.json').read_text())
    r=json.loads((ROOT/'private-component-receipt.json').read_text())
    d=next(x for x in a if x['name']=='Body'); b=next(x for x in r['objects'] if x['name']=='Body')
    groups=b['groups'][0]['components']
    selected=sorted(range(len(groups)),key=lambda i:(-groups[i]['T'],i))[:4]
    assert [groups[i]['T'] for i in selected]==[899,574,534,534]
    pick=np.concatenate([np.asarray(groups[i]['triangle_indices'],int) for i in selected])
    faces=np.asarray(d['I'],int)[pick]; assert len(pick)==len(np.unique(pick))==2541
    used=np.unique(faces);faces=np.searchsorted(used,faces)
    p=np.asarray(d['P'],float)[used]
    # The original renderer looks from -Y at yaw 0, with +X camera right.
    # Transform to our model coordinates x, vertical, depth: [source X, source Z, source Y].
    # Our basis at yaw zero looks from -Z; yaw+90 reads source +Y as right.
    p=p[:,[0,2,1]]
    mid=(p.min(0)+p.max(0))/2; p-=mid
    dims=np.ptp(p,axis=0); scale=.72*SIZE/max(dims[1],np.hypot(dims[0],dims[2]))
    return p,faces,scale,{'vertices':len(p),'triangles':len(faces),'selected_component_triangles':[899,574,534,534],
        'source_geometry_sha256':sha(ROOT/'private-geometry-arrays.json'),'source_component_sha256':sha(ROOT/'private-component-receipt.json'),
        'pixel_scale':scale,'source_fbx_sha256':r['sha256']}
def render(p,f,scale,yaw,pitch):
    q=p@basis(yaw,pitch).T; uv=q[:,:2]*[scale,-scale]+SIZE/2
    z=np.full((SIZE,SIZE),-np.inf);rgb=np.full((SIZE,SIZE,3),[240,240,240],np.uint8)
    light=np.array([-.4,.65,.8]);light/=np.linalg.norm(light)
    normals=np.cross(q[f[:,1]]-q[f[:,0]],q[f[:,2]]-q[f[:,0]])
    normals/=np.maximum(np.linalg.norm(normals,axis=1)[:,None],1e-15)
    for ind,n in zip(f,normals):
        t=uv[ind];lo=np.maximum(np.floor(t.min(0)).astype(int),0)
        hi=np.minimum(np.ceil(t.max(0)).astype(int),SIZE-1)
        if np.any(lo>hi):continue
        x0,y0=lo;x1,y1=hi;X,Y=np.meshgrid(np.arange(x0,x1+1)+.5,np.arange(y0,y1+1)+.5)
        u=t[1]-t[0];v=t[2]-t[0];det=u[0]*v[1]-u[1]*v[0]
        if abs(det)<1e-12:continue
        dx,dy=X-t[0,0],Y-t[0,1]
        a=(dx*v[1]-dy*v[0])/det;b=(u[0]*dy-u[1]*dx)/det;c=1-a-b
        dep=c*q[ind[0],2]+a*q[ind[1],2]+b*q[ind[2],2]
        zz=z[y0:y1+1,x0:x1+1];valid=(a>=-1e-9)&(b>=-1e-9)&(c>=-1e-9)&(dep>zz)
        zz[valid]=dep[valid]
        color=np.clip(np.array([170,156,200])*(.58+.42*abs(n@light)),0,255).astype(np.uint8)
        rgb[y0:y1+1,x0:x1+1][valid]=color
    return np.isfinite(z),rgb
def preflight():
    p,f,scale,meta=source(); obs=[render(p,f,scale,*a) for a in TRAIN]
    mirrors=[]
    for k in range(4):
        a=obs[k][0];b=obs[k+4][0][:,::-1];xor=int((a^b).sum());u=int((a|b).sum())
        mirrors.append({'axis':k*45,'xor':xor,'union':u,'rate':xor/u})
    if max(r['rate'] for r in mirrors)>.001:raise ValueError('Actual source violates mirror preflight')
    for idx in (0,2):
        Image.fromarray(obs[idx][1]).save(D/f'anchor-{idx*45:03}.png')
    r={'source':meta,'true_source_mirror':mirrors,'anchor_sha256':{n:sha(D/n)for n in ['anchor-000.png','anchor-090.png']}}
    with (D/'source-preflight.json').open('x')as fp:json.dump(r,fp,indent=1,allow_nan=False)
if __name__=='__main__':preflight()
