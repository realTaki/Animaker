"""Source-only capture. Only train RGB/mask/known lights passed into fitter."""
import argparse, json, hashlib, time
from pathlib import Path
import numpy as np
from PIL import Image
from geometry import *
from collections import Counter

ROOT=Path(__file__).resolve().parent
# Actual Lumine Body upper mesh includes the ears; Face shell has no ears.
# Fixed x-plane selects the positive protruding ear region from the actual connected source.
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def plane_clip(P,F,N,x=78.,keep=True):
    # Sutherland-Hodgman clipping; linearly interpolate authored normals on split edges.
    V=[];T=[];norm=[]
    for ids,ns in zip(F,N):
        l=[(P[i].copy(),n.copy()) for i,n in zip(ids,ns)];o=[]
        for A,B in zip(l,l[1:]+l[:1]):
            va=(A[0][0]-x)*(1 if keep else -1);vb=(B[0][0]-x)*(1 if keep else -1)
            if va>=0:o.append(A)
            if (va>=0)!=(vb>=0):
                t=va/(va-vb);p=A[0]+(B[0]-A[0])*t;p[0]=x;n=A[1]+(B[1]-A[1])*t;o.append((p,n))
        if len(o)<3:continue
        for j in range(1,len(o)-1):
            t=[o[0],o[j],o[j+1]];idx=[]
            for pp,nn in t:idx.append(len(V));V.append(pp)
            T.append(idx);norm.append([v[1] for v in t])
    # Weld exact split coordinates with numerical subnanometre rounding confined to the cut representation.
    V=np.asarray(V);Q,vi=np.unique(np.round(V,9),axis=0,return_inverse=True)
    return Q,vi[np.asarray(T)],np.asarray(norm)
def source(path):
    a=np.load(path);P=a['P']*1000-ORIGIN;F=a['I'];nn=a['N'];ids=np.where(a['triangle_part']==6)[0]
    p,f,n=plane_clip(P,F[ids],nn[ids]); cP,cF,cN=plane_clip(P,F[ids],nn[ids],keep=False)
    other=(a['triangle_part']!=6)&(a['triangle_part']<=6)
    ctxP=np.concatenate([P,cP]);ctxF=np.concatenate([F[other],cF+len(P)]);ctxN=np.concatenate([nn[other],cN])
    return p,f,n,ctxP,ctxF,ctxN
def geom_norms(p,f):
    T=p[f];A=np.cross(T[:,1]-T[:,0],T[:,2]-T[:,0]);v=np.zeros_like(p)
    for j in range(3):np.add.at(v,f[:,j],A)
    v/=np.maximum(np.linalg.norm(v,axis=1)[:,None],1e-20)
    return v[f]
def camera_slug(y,e):return f'y{y:+g}_e{e:+g}'.replace('+','p').replace('-','m').replace('.','d')
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--source',type=Path,required=True);ap.add_argument('--phase',choices=['train','held'],required=True);a=ap.parse_args()
    proto=json.load(open(ROOT/'protocol.json'))
    if sha(a.source)!=proto['source_sha256']:raise ValueError('source mismatch')
    if a.phase=='held':
        freeze=json.load(open(ROOT/'freeze.json'))
        for r in freeze['files']:
            if sha(ROOT/r['path'])!=r['sha256']:raise ValueError('candidate freeze mismatch')
    p,f,n,cp,cf,cn=source(a.source)
    d=ROOT/a.phase;d.mkdir(exist_ok=True)
    receipt={'sourceSHA256':sha(a.source),'actualCutV':len(p),'actualCutT':len(f),'phase':a.phase,'cameras':[]}
    print('source cut',len(p),len(f),'x extent',p[:,0].min(),p[:,0].max(),flush=True)
    ng=geom_norms(p,f)
    for y,e in proto['cameras'][a.phase]:
        R=cam(y,e);slug=camera_slug(y,e);z,i,g=raster(p,f,R,ng);za,ia,auth=raster(p,f,R,n);zc,ic,gnc=raster(cp,cf,R,cn)
        mask=np.isfinite(z)
        Image.fromarray(np.uint8(mask)*255).save(d/f'{slug}-mask.png')
        Image.fromarray(image(z,g,R)).save(d/f'{slug}-clay.png')
        Image.fromarray(image(za,auth,R)).save(d/f'{slug}-authored.png')
        if a.phase=='train' and y==45 and e==0:
            # Six signed known camera-axis lights. Ideal Lambertian image observations from actual geometric normals.
            for k,L in enumerate(np.vstack([np.eye(3),-np.eye(3)])):
                intensity=np.zeros((H,W),np.uint8);intensity[mask]=np.rint(255*np.clip(g[mask]@(L@R),0,1)).astype(np.uint8)
                Image.fromarray(intensity).save(d/f'{slug}-light{k}.png')
        if a.phase=='held':
            np.savez_compressed(d/f'{slug}-truth-private.npz',depth=z,normal=g,contextDepth=zc)
            # Same source geometry in context; only masked region is different.
            srcimg=image(zc,gnc,R);m=mask&(z>zc);srcimg[m]=image(za,auth,R)[m];Image.fromarray(srcimg).save(d/f'{slug}-context.png')
        receipt['cameras'].append(dict(yaw=y,elev=e,slug=slug,maskPixels=int(mask.sum()),cameraR=R.tolist()))
    if a.phase=='held':np.savez_compressed(d/'source-geometry-private.npz',P=p,I=f,N=n,CP=cp,CI=cf,CN=cn)
    else:
        # Source truth geometry remains with source-only preprocessor, not copied to fit input.
        pass
    receipt['files']={x.name:sha(x) for x in sorted(d.glob('*'))}
    (d/'receipt.json').write_text(json.dumps(receipt,indent=2))
if __name__=='__main__':main()
