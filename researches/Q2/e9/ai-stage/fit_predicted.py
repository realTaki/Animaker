"""One-shot normal-map eligibility + fit; reads original observation masks, no eval truth."""
import argparse, json, math, sys, time
from pathlib import Path
import numpy as np
from scipy.ndimage import affine_transform
from PIL import Image
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from fit import CFG,sha,dump,load_observations,intervals,integrate

def alignment(rgb,m):
    W=m.shape[0]; center=(W-1)/2; pred=rgb.max(axis=-1)>64
    best=None
    for k,scale in enumerate(np.linspace(.90,1.10,11)):
        z=affine_transform(pred.astype(np.uint8),np.eye(2)/scale,offset=np.full(2,center*(1-1/scale)),order=0,mode='constant',cval=0,prefilter=False)>0
        for dy in range(-16,17):
            yy0=max(0,dy);yy1=min(W,W+dy);ys=slice(yy0,yy1); zs=slice(yy0-dy,yy1-dy)
            for dx in range(-16,17):
                xx0=max(0,dx);xx1=min(W,W+dx);xs=slice(xx0,xx1);wx=slice(xx0-dx,xx1-dx)
                a=z[zs,wx];b=m[ys,xs];inter=np.count_nonzero(a&b); pred_count=np.count_nonzero(a);union=pred_count+np.count_nonzero(m)-inter
                iou=inter/union
                key=(-iou,abs(math.log(scale)),dy*dy+dx*dx,k,dy,dx)
                if best is None or key<best[0]:best=(key,float(scale),dy,dx)
    (key,s,dy,dx)=best;offset=np.full(2,center)-(np.full(2,center)+[dy,dx])/s
    mat=np.eye(2)/s;weight=affine_transform(pred.astype(float),mat,offset=offset,order=1,prefilter=False)
    fg=affine_transform(pred.astype(np.uint8),mat,offset=offset,order=0,prefilter=False)>0
    color=np.stack([affine_transform(rgb[...,k]*pred,mat,offset=offset,order=1,prefilter=False)/np.maximum(weight,1e-12) for k in range(3)],axis=-1)
    vector=color/127.5-1;norm=np.linalg.norm(vector,axis=-1)
    n=vector/np.maximum(norm[...,None],1e-12)
    valid=fg&m&(weight>1e-12)&(norm>=.5)&(norm<=1.6)&(n[...,2]>CFG['normal_eps'])
    n[~valid]=0
    iou=np.count_nonzero(fg&m)/np.count_nonzero(fg|m)
    return n.astype(np.float32),valid,fg,dict(scale=s,dy=int(dy),dx=int(dx),search_best_iou=float(-key[0]),selected_actual_iou=float(iou),valid_fraction=float(valid.sum()/m.sum()),source_mask_pixels=int(m.sum()),generated_original_mask_pixels=int(pred.sum()),registered_mask_pixels=int(fg.sum()),registered_valid_pixels=int(valid.sum()))

def main():
    p=argparse.ArgumentParser();p.add_argument('--generated',type=Path,required=True);p.add_argument('--observations',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    start=time.perf_counter();a.output.mkdir(parents=True,exist_ok=False); img=Image.open(a.generated)
    obs=load_observations(a.observations);cam,o=obs[0];assert cam['yaw_deg']==0 and cam['elevation_deg']==0
    x,y=img.size; rect=min(x,y)/max(x,y)>=.99
    receipt=dict(generated_sha256=sha(a.generated),generated_size=[x,y],generated_mode=img.mode,generated_format=img.format,aspect_eligible=bool(rect),source_observation_manifest_sha256=sha(a.observations/'cameras.json'))
    if not(rect and img.mode in ('RGB','RGBA','P') and img.format=='PNG'):
        receipt.update(eligible=False,reason='aspect/mode/format')
        dump(a.output/'freeze.json',receipt);return
    rgb=np.asarray(img.convert('RGB').resize((cam['size'],cam['size']),Image.Resampling.BILINEAR)).astype(float)
    N,valid,fg,align=alignment(rgb,o['mask'])
    pth=a.output/'registered-prediction.npz';np.savez_compressed(pth,normal=N,valid=valid,mask=fg)
    eligible=align['selected_actual_iou']>=.90 and align['valid_fraction']>=.90
    receipt.update(alignment=align,registered_sha256=sha(pth),eligible=bool(eligible),elapsed_s=time.perf_counter()-start)
    if eligible:
        Y,X,lo,hi,ntotal=intervals(obs,0);mask=np.zeros(o['mask'].shape,bool);mask[Y,X]=True
        z,group,dg=integrate(mask,N,o['labels'],Y,X,lo,hi,True)
        dd=np.full(mask.shape,np.nan,np.float32);dd[Y,X]=z/cam['scale'];c=np.full(mask.shape,-1,np.int32);c[Y,X]=group
        q=a.output/'E-predicted-split-00.npz';np.savez_compressed(q,depth_m=dd,component=c,valid=mask)
        v=np.maximum(lo-z,0)+np.maximum(z-hi,0)
        dg.update(hull_violation_rate=float((v>1e-6).mean()),hull_violation_mean_mm=float(v.mean()/cam['scale']*1e3),sha256=sha(q),common_hull_pixels=len(Y))
        receipt['candidate']=dg
    else:receipt['reason']='fixed mask IoU or valid-prediction coverage gate'
    receipt['total_s']=time.perf_counter()-start
    dump(a.output/'freeze.json',receipt)
    print(json.dumps(receipt,indent=2,allow_nan=False),flush=True)
if __name__=='__main__':main()
