"""Actual Manju source semantic anterior base; bounded local normal residual."""
import argparse,hashlib,json,math,struct,time
from pathlib import Path
import numpy as np
from scipy.ndimage import affine_transform
from scipy.optimize import lsq_linear
from PIL import Image
HERE=Path(__file__).resolve().parent;CFG=json.loads((HERE/'config.json').read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,o):Path(p).write_text(json.dumps(o,indent=2,allow_nan=False)+'\n')
def rot(cam):
    a=np.radians(cam['yaw']);return np.array([[np.cos(a),0,-np.sin(a)],[0,1,0],[np.sin(a),0,np.cos(a)]])
def project(P,cam):
    Q=P@rot(cam).T;return np.c_[cam['centerX']+cam['pxPerH']*Q[:,0],180-(Q[:,1]-cam['centerY'])*cam['pxPerH'],Q[:,2]]
def geom_normals(P,F):
    cross=np.cross(P[F[:,1]]-P[F[:,0]],P[F[:,2]]-P[F[:,0]])
    n=np.zeros_like(P,dtype=float)
    for a in range(3):np.add.at(n,F[:,a],cross)
    n/=np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1e-12)
    return n
def raster(P,F,cam):
    W=cam['width'];H=cam['height'];Q=project(P,cam);N=np.cross(P[F[:,1]]-P[F[:,0]],P[F[:,2]]-P[F[:,0]])
    visible=N@rot(cam)[2]>0;z=np.full((H,W),-np.inf,float)
    for k,(a,b,c) in enumerate(Q[F]):
        if not visible[k]:continue
        x0=max(0,math.floor(min(a[0],b[0],c[0])));x1=min(W-1,math.ceil(max(a[0],b[0],c[0])));y0=max(0,math.floor(min(a[1],b[1],c[1])));y1=min(H-1,math.ceil(max(a[1],b[1],c[1])))
        if x0>x1 or y0>y1:continue
        den=(b[1]-c[1])*(a[0]-c[0])+(c[0]-b[0])*(a[1]-c[1])
        if abs(den)<1e-10:continue
        X,Y=np.meshgrid(np.arange(x0,x1+1)+.5,np.arange(y0,y1+1)+.5)
        u=((b[1]-c[1])*(X-c[0])+(c[0]-b[0])*(Y-c[1]))/den;v=((c[1]-a[1])*(X-c[0])+(a[0]-c[0])*(Y-c[1]))/den;w=1-u-v
        q=u*a[2]+v*b[2]+w*c[2];s=z[y0:y1+1,x0:x1+1];m=(u>=-1e-8)&(v>=-1e-8)&(w>=-1e-8)&(q>s);s[m]=q[m]
    return z
def glb_read(path):
    raw=Path(path).read_bytes();magic,ver,n=struct.unpack_from('<4sII',raw,0);assert magic==b'glTF' and ver==2 and n==len(raw)
    jlen,jtype=struct.unpack_from('<II',raw,12);assert jtype==0x4e4f534a
    jo=json.loads(raw[20:20+jlen]);bllen,btype=struct.unpack_from('<II',raw,20+jlen);assert btype==0x004e4942
    return jo,bytearray(raw[28+jlen:28+jlen+bllen])
def acc(g,b,i):
    a=g['accessors'][i];v=g['bufferViews'][a['bufferView']];dt=np.dtype({5126:'<f4',5123:'<u2',5125:'<u4'}[a['componentType']]);n={'SCALAR':1,'VEC2':2,'VEC3':3}[a['type']]
    return np.ndarray((a['count'],n),dt,buffer=b,offset=v.get('byteOffset',0)+a.get('byteOffset',0),strides=(v.get('byteStride',dt.itemsize*n),dt.itemsize))
def node(g,name):return g['meshes'][next(n for n in g['nodes'] if n['name']==name)['mesh']]['primitives'][0]
def glb_write(g,b,file):
    j=json.dumps(g,separators=(',',':')).encode();j+=b' '*((-len(j))%4)
    file.write_bytes(struct.pack('<4sII',b'glTF',2,12+8+len(j)+8+len(b))+struct.pack('<II',len(j),0x4e4f534a)+j+struct.pack('<II',len(b),0x004e4942)+b)
def alignment(img,m):
    W=360;center=(W-1)/2;rgb=np.asarray(img.convert('RGB').resize((W,W),Image.Resampling.BILINEAR)).astype(float);pred=rgb.max(axis=-1)>64
    best=None;total=int(m.sum());shift=CFG['align_translation_px']
    for k,s in enumerate(np.linspace(*CFG['align_scale_minmax'],11)):
        z=affine_transform(pred.astype(np.uint8),np.eye(2)/s,offset=np.full(2,center*(1-1/s)),order=0,mode='constant',cval=0,prefilter=False)>0
        for dy in range(-shift,shift+1):
            y0=max(0,dy);y1=min(W,W+dy)
            for dx in range(-shift,shift+1):
                x0=max(0,dx);x1=min(W,W+dx);a=z[y0-dy:y1-dy,x0-dx:x1-dx];b=m[y0:y1,x0:x1]
                inter=int(np.count_nonzero(a&b));uni=int(a.sum())+total-inter;iou=inter/uni;key=(-iou,abs(math.log(s)),dy*dy+dx*dx,k,dy,dx)
                if best is None or key<best[0]:best=(key,float(s),dy,dx)
    key,s,dy,dx=best;mat=np.eye(2)/s;offset=np.full(2,center)-(np.full(2,center)+[dy,dx])/s
    wt=affine_transform(pred.astype(float),mat,offset,order=1,prefilter=False)
    fg=affine_transform(pred.astype(np.uint8),mat,offset,order=0,prefilter=False)>0
    c=np.stack([affine_transform(rgb[...,k]*pred,mat,offset,order=1,prefilter=False)/np.maximum(wt,1e-12) for k in range(3)],axis=-1)
    raw=c/127.5-1;norm=np.linalg.norm(raw,axis=-1);N=raw/np.maximum(norm[...,None],1e-12)
    valid=fg&m&(wt>1e-12)&(norm>=.5)&(norm<=1.6)&(N[...,2]>CFG['normal_epsilon']);N[~valid]=0
    iou=np.count_nonzero(fg&m)/np.count_nonzero(fg|m);return N.astype(np.float32),valid,fg,dict(scale=s,dx=dx,dy=dy,iou=float(iou),valid_fraction=float(valid.sum()/m.sum()))
def support(P,S,C,E0,E1,common,rim0,rim1):
    allF=np.vstack([S,C,E0,E1]);e=np.sort(np.vstack([allF[:,[0,1]],allF[:,[1,2]],allF[:,[2,0]]]),axis=1);edges,c=np.unique(e,axis=0,return_counts=True)
    protected=np.unique(np.r_[C.ravel(),E0.ravel(),E1.ravel(),common,rim0,rim1,edges[c==1].ravel()])
    x,y=P[:,:2].T;w=np.zeros(len(P))
    for cx,cy,rx,ry in CFG['roi_centers_radii']:
        r=np.clip(1-((x-cx)/rx)**2-((y-cy)/ry)**2,0,1);q=r*r*r*(10+r*(-15+6*r));w=np.maximum(w,q)
    use=np.zeros(len(P),bool);use[np.unique(S)]=True;w[~use]=0;w[protected]=0;return w,protected
def edge_observations(P,F,S,w,rows):
    edges=np.unique(np.sort(np.vstack([S[:,[0,1]],S[:,[1,2]],S[:,[2,0]]]),axis=1),axis=0);edges=edges[(w[edges]>0).any(axis=1)]
    V=P[edges[:,1]]-P[edges[:,0]];mid=P[edges].mean(1);nn=geom_normals(P,F)[edges].mean(1);nn/=np.maximum(np.linalg.norm(nn,axis=-1,keepdims=True),1e-12)
    W=[];target=[];diagn=[]
    for row in rows:
        cam=row['camera'];R=rot(cam);q=project(mid,cam);W0=cam['width'];H=cam['height'];x=np.floor(q[:,0]).astype(int);y=np.floor(q[:,1]).astype(int);inside=(x>=0)&(x<W0)&(y>=0)&(y<H);xx=x.clip(0,W0-1);yy=y.clip(0,H-1)
        dep=raster(P,F,cam);ncos=nn@R[2]
        visible=inside&(q[:,2]>=dep[yy,xx]-CFG['view_visibility_px']/cam['pxPerH'])&(ncos>=CFG['view_cos_min'])&row['skin'][yy,xx]&np.isfinite(dep[yy,xx])
        nw=row['normal'][yy,xx]@R;good=visible&row['valid'][yy,xx]&(np.abs(nw[:,2])>=CFG['normal_world_z_min'])
        n_z=np.where(np.abs(nw[:,2])>=CFG['normal_world_z_min'],nw[:,2],1.)
        g=-np.einsum('ij,ij->i',nw,V)/n_z;g=np.clip(g,-CFG['max_edge_delta_H'],CFG['max_edge_delta_H'])*CFG['relief_strength']
        ww=np.where(good,np.maximum(ncos,0.)**CFG['view_weight_exponent'],0.);W.append(ww);target.append(g)
        diagn.append(dict(frame=row['frame'],all_roi_edges=len(edges),actual_base_visible_skin_edges=int(visible.sum()),eligible_generated_edges=int(good.sum()),local_eligible_fraction=float(good.sum()/visible.sum()) if visible.any() else 0.,abs_target_mean_H=float(np.abs(g[good]).mean()) if good.any() else None))
    return edges,np.stack(W),np.stack(target),diagn
def fit_delta(P,edges,w,weights,target,k):
    active=np.flatnonzero(w>0);ix=np.full(len(P),-1,int);ix[active]=np.arange(len(active));M=[];rhs=[]
    ww=weights[:k];gg=target[:k];sumw=ww.sum(0)
    for i,(a,b) in enumerate(edges):
        if sumw[i]>0:
            # Unit normalized per-edge budget, view direction weights only distribute it.
            for j in range(k):
                if ww[j,i]<=0:continue
                row=np.zeros(len(active));u=np.sqrt(ww[j,i]/sumw[i])
                if ix[a]>=0:row[ix[a]]=-w[a]*u
                if ix[b]>=0:row[ix[b]]=w[b]*u
                M.append(row);rhs.append(gg[j,i]*u)
        row=np.zeros(len(active));u=np.sqrt(CFG['edge_smooth_weight'])
        if ix[a]>=0:row[ix[a]]=-w[a]*u
        if ix[b]>=0:row[ix[b]]=w[b]*u
        M.append(row);rhs.append(0.)
    for i,a in enumerate(active):
        row=np.zeros(len(active));row[i]=np.sqrt(CFG['amplitude_prior_weight'])*w[a];M.append(row);rhs.append(0.)
    sol=lsq_linear(np.asarray(M),np.asarray(rhs),bounds=(-CFG['max_delta_H'],CFG['max_delta_H']),tol=1e-10,max_iter=150)
    delta=np.zeros(len(P));delta[active]=sol.x*w[active]
    return delta,dict(active_vertices=len(active),status=int(sol.status),cost=float(sol.cost),optimality=float(sol.optimality),max_delta_H=float(np.abs(delta).max()),changed_vertices=int((delta!=0).sum()),data_edges=int((sumw>0).sum()))
def main():
    p=argparse.ArgumentParser();p.add_argument('--study',required=True,type=Path);p.add_argument('--input',required=True,type=Path);p.add_argument('--generated-front',required=True,type=Path);p.add_argument('--generated-oblique',required=True,type=Path);p.add_argument('--output',required=True,type=Path);a=p.parse_args()
    t=time.perf_counter();d=a.study/'native-face-template'
    assert sha(d/'native-face.glb')==CFG['base_glb_sha256'];assert sha(d/'aperture.npz')==CFG['base_aperture_sha256'];assert sha(d/'front.npz')==CFG['base_carrier_sha256'];assert sha(d/'front-cage.json')==CFG['base_cage_sha256'];assert sha(a.input/'receipt.json')==CFG['input_receipt_sha256'];assert sha(a.study/'registered-cameras.json')==CFG['source_camera_sha256'];assert sha(d/'hrnet-f040-camera.json')==CFG['source_camera_f040_sha256']
    data=dict(np.load(d/'aperture.npz'));P=data['P'].astype(np.float32).astype(float);S,C,E0,E1=[data[k] for k in ['S','C','E0','E1']];F=np.vstack([S,C,E0,E1])
    w,protected=support(P,S,C,E0,E1,data['common'],data['rim0'],data['rim1'])
    a.output.mkdir(parents=True,exist_ok=False);source=json.loads((a.input/'receipt.json').read_text());rows=[];rec=[]
    for i,(p,src) in enumerate(zip([a.generated_front,a.generated_oblique],source['rows'])):
        img=Image.open(p);x,y=img.size;row=dict(frame=src['frame'],generated_sha256=sha(p),original_size=[x,y],format=img.format,mode=img.mode)
        if min(x,y)/max(x,y)<.99 or img.format!='PNG' or img.mode not in ('RGB','RGBA','P'):
            row['eligible']=False;rec.append(row);continue
        mp=a.input/f'whole-f{src["frame"]:03d}.png';sp=a.input/f'skin-f{src["frame"]:03d}.png'
        assert sha(mp)==src['source_mask_sha256'] and sha(sp)==src['source_skin_sha256'];m=np.asarray(Image.open(mp))>128;skin=np.asarray(Image.open(sp))>128
        N,valid,fg,align=alignment(img,m);q=a.output/f'registered-{i:02d}.npz';np.savez_compressed(q,normal=N,valid=valid,mask=fg)
        row.update(alignment=align,eligible=align['iou']>=CFG['min_iou'] and align['valid_fraction']>=CFG['min_valid_vector_fraction'],registered_sha256=sha(q))
        rec.append(row);rows.append(dict(frame=src['frame'],camera=src['camera'],normal=N,valid=valid,skin=skin))
    freeze=dict(config_sha256=sha(HERE/'config.json'),fit_sha256=sha(HERE/'fit_native.py'),input_receipt_sha256=sha(a.input/'receipt.json'),base_sha256=sha(d/'native-face.glb'),registration=rec,eligible=all(r['eligible'] for r in rec),protected_vertices=len(protected),actual_editable_vertices=int((w>0).sum()))
    if not freeze['eligible'] or len(rows)!=2:
        dump(a.output/'freeze.json',freeze);print(json.dumps(freeze,indent=2));return
    Ed,W,G,diag=edge_observations(P,F,S,w,rows);freeze['edge_observations']=diag
    freeze['local_eligible']=all(o['local_eligible_fraction']>=CFG['min_local_valid_edge_fraction'] for o in diag)
    if not freeze['local_eligible']:
        dump(a.output/'freeze.json',freeze);print(json.dumps(freeze,indent=2));return
    result={}
    for k,arm in enumerate(['B-front','C-two-view'],1):
        delta,di=fit_delta(P,Ed,w,W,G,k);Q=P.copy();Q[:,2]+=delta;Q=Q.astype(np.float32)
        assert np.array_equal(Q[w==0],P[w==0].astype(np.float32));assert np.array_equal(Q[:,:2],P[:,:2].astype(np.float32));assert np.max(np.abs(Q[:,2]-P[:,2]))<=CFG['max_delta_H']+1e-7
        # Alter actual existing GLB skin P and normals only, never recreate UVs or optics.
        g,b=glb_read(d/'native-face.glb');pr=node(g,'native_main_skin_and_common_collar');ids=np.unique(S);old=acc(g,b,pr['attributes']['POSITION']);assert np.array_equal(old,P[ids].astype(np.float32))
        old[:]=Q[ids];at=g['accessors'][pr['attributes']['POSITION']];at['min']=old.min(0).tolist();at['max']=old.max(0).tolist()
        nold=acc(g,b,pr['attributes']['NORMAL']);N=geom_normals(Q.astype(float),np.vstack([S,C]));changed=np.flatnonzero(Q[:,2]!=P[:,2].astype(np.float32));inc=np.unique(S[np.isin(S,changed).any(axis=1)])
        nupdate=np.isin(ids,inc)&~np.isin(ids,protected);nold[nupdate]=N[ids[nupdate]].astype(np.float32);an=g['accessors'][pr['attributes']['NORMAL']];an['min']=nold.min(0).tolist();an['max']=nold.max(0).tolist()
        glb=a.output/(arm+'.glb');glb_write(g,b,glb)
        npz=a.output/(arm+'.npz');np.savez_compressed(npz,P=Q,F=F,delta_z=Q[:,2]-P[:,2],support=w,protected=protected)
        di.update(npz_sha256=sha(npz),glb_sha256=sha(glb),actual_normal_changed_count=int(nupdate.sum()),float32_changed_vertices=int(len(changed)))
        result[arm]=di
    freeze['arms']=result;freeze['elapsed_s']=time.perf_counter()-t;dump(a.output/'freeze.json',freeze);print(json.dumps(freeze,indent=2,allow_nan=False))
if __name__=='__main__':main()
