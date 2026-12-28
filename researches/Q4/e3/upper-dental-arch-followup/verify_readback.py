"""Read-only alternate raster/receipt verification; no fitting."""
import argparse,json
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from common import C,sha,read_glb,make,dump
from source_observe import load_upper

def raster_alt(P,F,view,S):
    yaw,pitch=np.radians(view);near=np.array([np.cos(pitch)*np.sin(yaw),np.sin(pitch),np.cos(pitch)*np.cos(yaw)])
    right=np.array([np.cos(yaw),0.,-np.sin(yaw)]);up=np.cross(near,right)
    R=np.stack([right,up,near]);p=P@R.T;Q=p.copy();Q[:,:2]*=S/C['ortho_width_mm'];Q[:,1]*=-1;Q[:,:2]+=S/2
    Z=np.full((S,S),-np.inf);N=np.zeros((S,S,3))
    for f in F:
        t=Q[f];M=np.stack([t[1,:2]-t[0,:2],t[2,:2]-t[0,:2]],axis=1)
        if np.linalg.det(M)>=-1e-12:continue
        x0,y0=np.maximum(0,np.floor(t[:,:2].min(0)).astype(int));x1,y1=np.minimum(S-1,np.ceil(t[:,:2].max(0)).astype(int))
        if x0>x1 or y0>y1:continue
        yy,xx=np.mgrid[y0:y1+1,x0:x1+1];pos=np.stack([xx+.5,yy+.5],-1)
        uv=(pos-t[0,:2])@np.linalg.inv(M).T;B=np.concatenate([1-uv.sum(-1,keepdims=True),uv],axis=-1)
        z=B@t[:,2];buf=Z[y0:y1+1,x0:x1+1];good=(B.min(-1)>=-1e-9)&(z>buf)
        s=p[f];n=np.cross(s[1]-s[0],s[2]-s[0]);n/=np.linalg.norm(n)
        buf[good]=z[good];N[y0:y1+1,x0:x1+1][good]=n
    return np.isfinite(Z),Z,N

def main():
    a=argparse.ArgumentParser();a.add_argument('--source',type=Path,required=True);a.add_argument('--train',type=Path,required=True);a.add_argument('--fit',type=Path,required=True);a.add_argument('--result',type=Path,required=True);a.add_argument('--out',type=Path,required=True);a=a.parse_args()
    assert not a.out.exists()
    P,F=load_upper(a.source);result=json.loads(a.result.read_text());fr=json.loads((a.fit/'freeze.json').read_text());assert sha(a.fit/'freeze.json')==result['freeze_sha256']
    for n,h in fr['candidateFiles'].items():assert sha(a.fit/n)==h
    tr=[]
    for i,v in enumerate(C['train_views']):
        m,d,n=raster_alt(P,F,v,C['fit_resolution']);obs_m=np.load(a.train/f'mask{i}.npy');obs_n=np.load(a.train/f'normal{i}.npy')
        delta=float(np.max(np.abs(n[m]-obs_n[m])));assert np.array_equal(m,obs_m) and delta<1e-10
        tr.append({'view':v,'foregroundPixels':int(m.sum()),'maskXor':0,'maxNormalAbsDifference':delta})
    posed={}
    for k in 'AB':
        Q,G,N=read_glb(a.fit/f'{k}.glb');params=result['arms'][k]['controls']['initialAndRoundTrace'][-1]['parameters'];Q2,G2=make(params);assert np.array_equal(G,G2) and np.max(np.abs(Q-Q2))<1e-4
        posed[k]=(Q,G)
    errors=[];S=C['held_resolution']
    for i,v in enumerate(C['held_views']):
        m,d,n=raster_alt(P,F,v,S)
        for k,(Q,G) in posed.items():
            M,D,N=raster_alt(Q,G,v,S);both=m&M;q=result['arms'][k]['perView'][i]
            values={'IoU':float(both.sum()/(m|M).sum()),'sourceCoverage':float(both.sum()/m.sum()),'commonDepthMAEMm':float(np.mean(np.abs(d[both]-D[both]))),'normalAngleMAEDeg':float(np.rad2deg(np.arccos(np.clip((n[both]*N[both]).sum(-1),-1,1))).mean())}
            assert (int(m.sum()),int(M.sum()),int(both.sum()))==(q['sourcePixels'],q['candidatePixels'],q['sharedPixels'])
            e={n:abs(v-q[n]) for n,v in values.items()};assert max(e.values())<1e-8;errors.append(e)
    dump(a.out,{'scope':'Same-author independent implementation, matrix inverse 2D barycentric and per-facet camera normals; 3 original train and 6x2 held replay. No fit or changed threshold. Not independent external reviewer.','source_sha256':C['source_sha256'],'rawResultSha256':sha(a.result),'freezeSha256':sha(a.fit/'freeze.json'),'training':tr,'heldRows':len(errors),'heldMaxAbsDifferences':{n:max(x[n] for x in errors) for n in errors[0]},'originalControlExportExactIndices':True})
    print(sha(a.out))
if __name__=='__main__':main()
