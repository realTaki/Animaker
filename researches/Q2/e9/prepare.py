"""Acquire exact private source observations and isolate source-truth evaluator data."""
import argparse, hashlib, json, math, time
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
CFG=json.loads((HERE/'config.json').read_text())

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,obj): Path(p).write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
def camera(yaw,elev,W,scale):
    a,e=np.radians([yaw,elev]); h=np.array([np.sin(a),-np.cos(a),0.])
    near=np.cos(e)*h+np.array([0.,0.,np.sin(e)])
    right=np.array([np.cos(a),np.sin(a),0.]); up=np.cross(near,right)
    return dict(yaw_deg=yaw,elevation_deg=elev,R=np.stack([right,up,near]).tolist(),scale=float(scale),size=W)

def raster(P,I,N,part,target,cam):
    W=cam['size']; R=np.asarray(cam['R']); s=cam['scale']
    Q=(P-target)@R.T; Q[:,:2]*=s; Q[:,0]+=W/2; Q[:,1]=W/2-Q[:,1]
    T=P[I]; cross=np.cross(T[:,1]-T[:,0],T[:,2]-T[:,0])
    g=cross/np.maximum(np.linalg.norm(cross,axis=1,keepdims=True),1e-30)
    G=g@R.T; A=N@R.T
    z=np.full((W,W),-np.inf,np.float64); ids=np.full((W,W),-1,np.int32)
    labels=np.zeros((W,W),np.uint8); gn=np.zeros((W,W,3),np.float32); an=gn.copy()
    for k,(a,b,c) in enumerate(Q[I]):
        if G[k,2]<=0 or int(part[k]) not in CFG['part_ids']: continue
        x0=max(0,math.floor(min(a[0],b[0],c[0]))); x1=min(W-1,math.ceil(max(a[0],b[0],c[0])))
        y0=max(0,math.floor(min(a[1],b[1],c[1]))); y1=min(W-1,math.ceil(max(a[1],b[1],c[1])))
        if x1<x0 or y1<y0: continue
        den=(b[1]-c[1])*(a[0]-c[0])+(c[0]-b[0])*(a[1]-c[1])
        if abs(den)<1e-12: continue
        X,Y=np.meshgrid(np.arange(x0,x1+1)+.5,np.arange(y0,y1+1)+.5)
        u=((b[1]-c[1])*(X-c[0])+(c[0]-b[0])*(Y-c[1]))/den
        v=((c[1]-a[1])*(X-c[0])+(a[0]-c[0])*(Y-c[1]))/den; w=1-u-v
        d=u*a[2]+v*b[2]+w*c[2]; sl=np.s_[y0:y1+1,x0:x1+1]
        hit=(u>=-1e-8)&(v>=-1e-8)&(w>=-1e-8)&(d>z[sl])
        if not hit.any(): continue
        z[sl][hit]=d[hit]; ids[sl][hit]=k; labels[sl][hit]=part[k]; gn[sl][hit]=G[k]
        nn=u[hit,None]*A[k,0]+v[hit,None]*A[k,1]+w[hit,None]*A[k,2]
        an[sl][hit]=nn/np.maximum(np.linalg.norm(nn,axis=1,keepdims=True),1e-30)
    m=ids>=0
    return m,labels,gn,an,z.astype(np.float32),ids

def main():
    p=argparse.ArgumentParser();p.add_argument('--source',required=True,type=Path);p.add_argument('--camera-receipt',required=True,type=Path);p.add_argument('--output',required=True,type=Path);a=p.parse_args()
    assert sha(a.source)==CFG['source_npz_sha256']; assert sha(a.camera_receipt)==CFG['camera_receipt_sha256']
    q=np.load(a.source); rec=json.loads(a.camera_receipt.read_text()); W=int(CFG['resolution']); s=float(q['scale'])*W/640
    target=q['target']; assert np.allclose(target,rec['target'],atol=1e-12); assert abs(float(q['scale'])-rec['pixel_scale_px_per_m'])<1e-8
    for f in ['observations','truth_only']: (a.output/f).mkdir(parents=True,exist_ok=False)
    receipts={}
    for kind,angles in [('train',CFG['train_angles_deg']),('held',CFG['held_angles_deg'])]:
        rows=[]
        for i,(yaw,elev) in enumerate(angles):
            cam=camera(yaw,elev,W,s)
            m,lab,gn,an,z,ids=raster(q['P'],q['I'],q['N'],q['triangle_part'],target,cam)
            name=f'{kind}-{i:02d}.npz'; truth_path=a.output/'truth_only'/name
            np.savez_compressed(truth_path,mask=m,labels=lab,depth_m=z,triangle_id=ids,geom_normal=gn,artist_normal=an)
            row=dict(name=name,camera=cam,truth_sha256=sha(truth_path),visible_pixels=int(m.sum()),unique_triangles=int(np.unique(ids[m]).size))
            if kind=='train':
                f=a.output/'observations'/name
                np.savez_compressed(f,mask=m,labels=lab,geom_normal=gn,artist_normal=an)
                row['observation_sha256']=sha(f)
            rows.append(row)
        receipts[kind]=rows
    dump(a.output/'observations'/'cameras.json',dict(train=[{'name':r['name'],'camera':r['camera'],'sha256':r['observation_sha256']} for r in receipts['train']],camera_convention='pixel centers; +towards; relative target origin; camera matrices map world axes to right, up, toward'))
    dump(a.output/'truth_only'/'receipt.json',dict(source_npz_sha256=sha(a.source),camera_receipt_sha256=sha(a.camera_receipt),source_url='https://hjtstudio.com/gi/10000007',groups=receipts))
    print('Prepared',[(k,len(v)) for k,v in receipts.items()])

if __name__=='__main__': main()
