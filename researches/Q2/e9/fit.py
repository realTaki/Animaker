"""Fit exclusively from exact observation masks and normals, never source mesh or truth."""
import argparse, hashlib, json, time
from pathlib import Path
import numpy as np
from scipy import ndimage,sparse
from scipy.sparse import csgraph
from scipy.sparse.linalg import spsolve

HERE=Path(__file__).resolve().parent
CFG=json.loads((HERE/'config.json').read_text())
ARMS=['A-hull-front','A-mid-hull','B-geom-poisson','C-geom-split','D-artist-split']
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,obj): Path(p).write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
def load_observations(folder):
    rows=json.loads((folder/'cameras.json').read_text())['train']
    out=[]
    for row in rows:
        path=folder/row['name']; assert sha(path)==row['sha256']
        with np.load(path) as a:
            assert set(a.files)=={'mask','labels','geom_normal','artist_normal'}
            out.append((row['camera'],{k:a[k] for k in a.files}))
    return out

def intervals(obs,ix):
    cam,a=obs[ix]; m=a['mask']; W=cam['size']; R=np.asarray(cam['R'])
    Y,X=np.where(m); x=X+.5-W/2; y=W/2-Y-.5
    depths=np.arange(-W//2,W//2+1,dtype=np.float64)
    lo=np.full(len(X),np.inf); hi=np.full(len(X),-np.inf)
    other=[(np.asarray(c['R'])@R.T,ndimage.binary_dilation(o['mask'],iterations=CFG['mask_dilation_px'])) for i,(c,o) in enumerate(obs) if i!=ix]
    for start in range(0,len(X),256):
        end=min(start+256,len(X)); xx=x[start:end,None]; yy=y[start:end,None]; zz=depths[None,:]
        valid=np.ones((len(xx),len(depths)),bool)
        for T,mask in other:
            u=np.floor(T[0,0]*xx+T[0,1]*yy+T[0,2]*zz+W/2).astype(int)
            v=np.floor(W/2-(T[1,0]*xx+T[1,1]*yy+T[1,2]*zz)).astype(int)
            inside=(u>=0)&(u<W)&(v>=0)&(v<W)
            valid &= inside & mask[v.clip(0,W-1),u.clip(0,W-1)]
        lo[start:end]=np.min(np.where(valid,zz,np.inf),axis=1)
        hi[start:end]=np.max(np.where(valid,zz,-np.inf),axis=1)
    ok=np.isfinite(lo)&np.isfinite(hi)
    return Y[ok],X[ok],lo[ok],hi[ok],int(m.sum())

def integrate(mask,N,labels,Y,X,lo,hi,split):
    start=time.perf_counter(); W=mask.shape[0]
    index=np.full(mask.shape,-1,np.int32); index[Y,X]=np.arange(len(Y))
    n=N[Y,X].astype(float); nz=n[:,2]; eps=CFG['normal_eps']
    p=(-n[:,0]/np.maximum(nz,eps)); q=(n[:,1]/np.maximum(nz,eps))
    A=[];B=[];G=[];weights=[];neighbors=0; normal_grazing=0;normal_jump=0; semantic_cut=0
    for dy,dx,slope in [(0,1,p),(1,0,q)]:
        good=(Y+dy<W)&(X+dx<W); ii=np.flatnonzero(good); jj=index[Y[ii]+dy,X[ii]+dx]; good=jj>=0; ii=ii[good];jj=jj[good]
        neighbors+=len(ii); valid=(nz[ii]>eps)&(nz[jj]>eps)
        normal_grazing+=int((~valid).sum())
        if split:
            ss=labels[Y[ii],X[ii]]==labels[Y[jj],X[jj]]
            angle=np.einsum('ij,ij->i',n[ii],n[jj])>=np.cos(np.radians(CFG['normal_jump_deg']))
            semantic_cut+=int((valid&~ss).sum());normal_jump+=int((valid&ss&~angle).sum()); valid &= ss&angle
        i=ii[valid];j=jj[valid]
        A.append(i);B.append(j);G.append(.5*(slope[i]+slope[j]));weights.append(np.minimum(nz[i],nz[j])**2)
    i=np.concatenate(A);j=np.concatenate(B);g=np.concatenate(G);w=np.concatenate(weights)
    count=len(Y)
    adj=sparse.coo_matrix((np.ones(2*len(i)),(np.r_[i,j],np.r_[j,i])),shape=(count,count)).tocsr()
    cc,comp=csgraph.connected_components(adj,directed=False)
    roots=np.full(cc,count,int);np.minimum.at(roots,comp,np.arange(count));sizes=np.bincount(comp,minlength=cc)
    L=sparse.coo_matrix((np.r_[w,w,-w,-w,np.ones(cc)],(np.r_[i,j,i,j,roots],np.r_[i,j,j,i,roots])),shape=(count,count)).tocsc()
    b=np.zeros(count);np.add.at(b,i,-w*g);np.add.at(b,j,w*g)
    z=spsolve(L,b); assert np.isfinite(z).all(); prepin=float(np.max(np.abs(z[roots])))
    if prepin>1e-7: raise RuntimeError('Numerical gauge pin failed')
    residual=z[j]-z[i]-g
    gap=CFG['gauge_quantile']; incompatible=0
    order=np.argsort(comp,kind='stable'); boundaries=np.r_[0,np.cumsum(sizes)]
    for k in range(cc):
        items=order[boundaries[k]:boundaries[k+1]]
        low=float(np.quantile(lo[items]-z[items],1-gap));high=float(np.quantile(hi[items]-z[items],gap))
        if low<=high: delta=high
        else: delta=.5*(low+high);incompatible+=1
        z[items]+=delta
    return z,comp,dict(edges_raw=int(neighbors),edges_retained=len(i),grazing_cut=normal_grazing,semantic_cut=semantic_cut,normal_jump_cut=normal_jump,component_count=int(cc),largest_component=int(sizes.max()),singletons=int((sizes==1).sum()),incompatible_gauge_components=incompatible,weighted_edge_rms_px=float(np.sqrt(np.sum(w*residual**2)/np.sum(w))) if len(i) else None,pinned_root_max_abs_px=prepin,elapsed_s=time.perf_counter()-start)

def main():
    p=argparse.ArgumentParser();p.add_argument('--observations',required=True,type=Path);p.add_argument('--output',required=True,type=Path);args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    obs=load_observations(args.observations); rows=[]; W=CFG['resolution']
    for ix,(cam,a) in enumerate(obs):
        t=time.perf_counter(); Y,X,lo,hi,ntotal=intervals(obs,ix); shape=(W,W); valid=np.zeros(shape,bool);valid[Y,X]=True
        scale=cam['scale']; interval_elapsed=time.perf_counter()-t
        row=dict(camera=cam,source_mask_pixels=ntotal,valid_hull_pixels=len(X),interval_elapsed_s=interval_elapsed,arms={})
        for arm in ARMS:
            t=time.perf_counter()
            if arm=='A-hull-front' or arm=='A-mid-hull':
                z=hi.copy() if arm=='A-hull-front' else (lo+hi)/2;comp=np.zeros(len(z),np.int32); diag={}
            else: z,comp,diag=integrate(valid,a['artist_normal'] if arm.startswith('D') else a['geom_normal'],a['labels'],Y,X,lo,hi,arm.startswith(('C','D')))
            d=np.full(shape,np.nan,np.float32);d[Y,X]=z/scale
            groups=np.full(shape,-1,np.int32);groups[Y,X]=comp
            path=args.output/f'{arm}-{ix:02d}.npz'; np.savez_compressed(path,depth_m=d,component=groups,valid=valid)
            violation=np.maximum(lo-z,0)+np.maximum(z-hi,0)
            diag.update(dict(sha256=sha(path),name=path.name,hull_violation_rate=float((violation>1e-6).mean()),hull_violation_mean_mm=float(violation.mean()/scale*1e3),elapsed_total_s=time.perf_counter()-t))
            row['arms'][arm]=diag
        rows.append(row)
        print('Fitted',ix,len(X),[(k,int(v.get('component_count',0))) for k,v in row['arms'].items()],flush=True)
    dump(args.output/'freeze.json',dict(arms=ARMS,input_camera_manifest_sha256=sha(args.observations/'cameras.json'),config_sha256=sha(HERE/'config.json'),fit_source_sha256=sha(HERE/'fit.py'),rows=rows))

if __name__=='__main__':main()
