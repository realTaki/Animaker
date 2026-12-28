"""Q2/e10 scoring of frozen actual meshes; this is the only stage reading truth depth."""
import argparse,json,time,math
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter,distance_transform_edt
from PIL import Image,ImageDraw,ImageFont
from fit import CFG,ARMS,sha,dump,normals
def mean(x): return float(np.mean(x)) if len(x) else None
def error(d,t,m):
    v=np.abs(d[m].astype(np.float64)-t[m])*1000
    return dict(n=int(len(v)),mae_mm=mean(v),p95_mm=float(np.quantile(v,.95)) if len(v) else None)
def coverage(d,t):
    m=np.isfinite(d);q=np.isfinite(t);both=m&q;u=m|q
    return dict(pred_pixels=int(m.sum()),truth_pixels=int(q.sum()),overlap_pixels=int(both.sum()),true_coverage=float(both.sum()/q.sum()) if q.any() else None,overdraw=float((m&~q).sum()/m.sum()) if m.any() else None,iou=float(both.sum()/u.sum()) if u.any() else None,own_intersection_error=error(d,t,both))
def local_high(d,m,labels):
    out=np.full(d.shape,np.nan,float)
    for k in CFG['relief_parts']:
        q=m&(labels==k);den=gaussian_filter(q.astype(float),CFG['gaussian_lowpass_sigma_px'],mode='constant')
        lo=gaussian_filter(np.where(q,d,0).astype(float),CFG['gaussian_lowpass_sigma_px'],mode='constant')/np.maximum(den,1e-12)
        out[q]=d[q]-lo[q]
    return out
def local_mask(q):
    m=q['mask'];Y=np.indices(m.shape)[0];yy=np.where(m)[0];frac=(Y-yy.min())/(yy.max()-yy.min())
    inside=(frac>=CFG['local_metric_y_min_fraction'])&(frac<=CFG['local_metric_y_max_fraction'])
    label=q['labels'];taper=np.zeros(m.shape,bool)
    for k in CFG['relief_parts']:
        a=label==k;taper|=a&(distance_transform_edt(a)>=CFG['local_metric_boundary_px'])
    return m&inside&taper
def seam(d,t,m,labels):
    result=[]
    for a,b in [(np.s_[:,:-1],np.s_[:,1:]),(np.s_[:-1,:],np.s_[1:,:])]:
        ok=m[a]&m[b]&(labels[a]!=labels[b]);e=np.abs((d[b][ok]-d[a][ok])-(t[b][ok]-t[a][ok]))*1e3;result.extend(e)
    return dict(edges=len(result),mae_mm=mean(result))
def roughness(d,m):
    xx=m[:,2:]&m[:,1:-1]&m[:,:-2];yy=m[2:,:]&m[1:-1,:]&m[:-2,:]
    e=np.r_[d[:,2:][xx]-2*d[:,1:-1][xx]+d[:,:-2][xx],d[2:,:][yy]-2*d[1:-1,:][yy]+d[:-2,:][yy]]*1e3
    return dict(edges=len(e),rms_mm=float(np.sqrt(np.mean(e**2))) if len(e) else None)
def mesh_stats(P,I):
    tri=P[I].astype(float);fn=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);area=np.linalg.norm(fn,axis=1);unit=fn/np.maximum(area[:,None],1e-30)
    ed=np.sort(np.concatenate([I[:,[0,1]],I[:,[1,2]],I[:,[2,0]]],axis=0),axis=1);ids=np.tile(np.arange(len(I)),3);order=np.lexsort((ed[:,1],ed[:,0]));ed=ed[order];ids=ids[order];starts=np.r_[0,np.flatnonzero((ed[1:]!=ed[:-1]).any(1))+1,len(ed)]
    cnt=np.diff(starts);ii=starts[:-1][cnt==2]
    angle=np.degrees(np.arccos(np.clip(np.sum(unit[ids[ii]]*unit[ids[ii+1]],axis=1),-1,1)))
    vn=np.zeros(P.shape,float)
    for j in range(3):np.add.at(vn,I[:,j],fn)
    vn/=np.maximum(np.linalg.norm(vn,axis=-1,keepdims=True),1e-30)
    return vn,dict(vertices=len(P),triangles=len(I),boundary_edges=int((cnt==1).sum()),nonmanifold_edges=int((cnt>2).sum()),degenerate=int((area<=1e-12).sum()),min_2area_m2=float(area.min()),adjacent_dihedral_mean_deg=mean(angle),adjacent_dihedral_p95_deg=float(np.quantile(angle,.95)),adjacent_dihedral_gt30=int((angle>30).sum()))
def render_mesh(P,I,N,cam):
    R=np.asarray(cam['R']);W=cam['size'];s=cam['scale'];q=P@R.T;N=N@R.T;q[:,:2]*=s;q[:,0]+=W/2;q[:,1]=W/2-q[:,1]
    fn=np.cross(P[I[:,1]]-P[I[:,0]],P[I[:,2]]-P[I[:,0]]);visible=fn@R[2]>0
    z=np.full((W,W),-np.inf,np.float32);normal=np.zeros((W,W,3),np.float32)
    for k,(a,b,c) in enumerate(q[I]):
        if not visible[k]:continue
        x0=max(0,math.floor(min(a[0],b[0],c[0])));x1=min(W-1,math.ceil(max(a[0],b[0],c[0])));y0=max(0,math.floor(min(a[1],b[1],c[1])));y1=min(W-1,math.ceil(max(a[1],b[1],c[1])))
        if x0>x1 or y0>y1:continue
        den=(b[1]-c[1])*(a[0]-c[0])+(c[0]-b[0])*(a[1]-c[1])
        if abs(den)<1e-10:continue
        X,Y=np.meshgrid(np.arange(x0,x1+1)+.5,np.arange(y0,y1+1)+.5);u=((b[1]-c[1])*(X-c[0])+(c[0]-b[0])*(Y-c[1]))/den
        v=((c[1]-a[1])*(X-c[0])+(a[0]-c[0])*(Y-c[1]))/den;w=1-u-v;dd=u*a[2]+v*b[2]+w*c[2]
        sl=np.s_[y0:y1+1,x0:x1+1];hit=(u>=-1e-8)&(v>=-1e-8)&(w>=-1e-8)&(dd>z[sl])
        if hit.any():
            z[sl][hit]=dd[hit];n=u[hit,None]*N[I[k,0]]+v[hit,None]*N[I[k,1]]+w[hit,None]*N[I[k,2]]
            normal[sl][hit]=n/np.maximum(np.linalg.norm(n,axis=-1,keepdims=True),1e-30)
    z[~np.isfinite(z)]=np.nan
    return z,normal
def matte(n,mask):
    light=np.array([-.36,.75,.78]);light/=np.linalg.norm(light);a=np.zeros(mask.shape+(3,),np.uint8);a[:]=[32,37,45];bright=(.42+.58*np.clip(n@light,0,1));a[mask]=np.clip(bright[mask,None]*[226,222,214],0,255).astype(np.uint8);return Image.fromarray(a)
def point_splat(d,cam0,cam):
    W=cam['size'];s=cam['scale'];y,x=np.where(np.isfinite(d));P=np.c_[(x+.5-W/2)/cam0['scale'],(W/2-y-.5)/cam0['scale'],d[y,x]]@np.asarray(cam0['R'])
    Q=P@np.asarray(cam['R']).T;xx=np.floor(Q[:,0]*s+W/2).astype(int);yy=np.floor(W/2-Q[:,1]*s).astype(int);v=(xx>=0)&(xx<W)&(yy>=0)&(yy<W)
    z=np.full(W*W,-np.inf);np.maximum.at(z,(yy[v]*W+xx[v]),Q[v,2]);z[~np.isfinite(z)]=np.nan
    return z.reshape(W,W).astype(np.float32)
def main():
    p=argparse.ArgumentParser();p.add_argument('--e9',type=Path,required=True);p.add_argument('--frozen',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    start=time.perf_counter();a.output.mkdir(parents=True,exist_ok=False)
    truthdir=a.e9/'private-dataset'/'truth_only';src=json.loads((truthdir/'receipt.json').read_text())
    frozen=json.loads((a.frozen/'freeze.json').read_text());assert frozen['config_sha256']==sha(Path(__file__).with_name('config.json'));assert frozen['fit_sha256']==sha(Path(__file__).with_name('fit.py'))
    front=src['groups']['train'][0];cam0=front['camera'];assert cam0['yaw_deg']==0
    p=truthdir/front['name'];assert sha(p)==front['truth_sha256'];q=dict(np.load(p));t=q['depth_m'];m=q['mask'].copy();base={};stats={};allP={}
    for key,arm in frozen['arms'].items():
        p=a.frozen/arm['name'];assert sha(p)==arm['sha256'];v=dict(np.load(p));base[key]=v;m &= np.isfinite(v['depth_m'])
        N,st=mesh_stats(v['P'],v['I']);stats[key]=st;allP[key]=(v['P'],v['I'],N)
    reference=base[ARMS[0]]
    for v in base.values():assert np.array_equal(v['I'],reference['I']) and np.array_equal(v['Y'],reference['Y']) and np.array_equal(v['X'],reference['X'])
    lm=local_mask(q)&m;th=local_high(np.where(m,t,0),m,q['labels'])
    yy=np.indices(m.shape)[0];ys=np.where(m)[0];fore=m&(q['labels']==1)&((yy-ys.min())/(ys.max()-ys.min())<CFG['forehead_start_fraction'])
    observed={};observed_imgs={'source':matte(q['artist_normal'],q['mask'])};obs_meshr={}
    for key,v in base.items():
        d=v['depth_m'];local=local_high(d,m,q['labels']);md,n=render_mesh(*allP[key],cam0);obs_meshr[key]=md;observed_imgs[key]=matte(n,np.isfinite(md));r=error(d,t,m)
        r['local_high_error']=error(local,th,lm);r['semantic_boundary_step']=seam(d,t,m,q['labels']);r['forehead_roughness']=roughness(d,fore);r['part_errors']={str(k):error(d,t,m&(q['labels']==k)) for k in [1,2,3,4,5,6]}
        r['mesh_stats']=stats[key];r['mesh_front_coverage']=coverage(md,t)
        observed[key]=r
    common_mesh=m.copy()
    for d in obs_meshr.values():common_mesh&=np.isfinite(d)
    for key,d in obs_meshr.items():observed[key]['mesh_front_common_error']=error(d,t,common_mesh)
    held=[];heldimgs=[]
    for i,row in enumerate(src['groups']['held']):
        pp=truthdir/row['name'];assert sha(pp)==row['truth_sha256'];v=dict(np.load(pp));cam=row['camera'];target=v['depth_m'];mm=v['mask'].copy();pm=mm.copy();out={};pout={}
        for key,p in allP.items():
            out[key]=render_mesh(*p,cam);pout[key]=point_splat(base[key]['depth_m'],cam0,cam)
            mm&=np.isfinite(out[key][0]);pm&=np.isfinite(pout[key])
        rec=dict(camera=cam,truth_pixels=int(v['mask'].sum()),mesh_common_pixels=int(mm.sum()),point_common_pixels=int(pm.sum()),arms={});imgs={'source':matte(v['artist_normal'],v['mask'])}
        for key,(d,n) in out.items():
            z=error(d,target,mm);z.update(coverage(d,target));p=error(pout[key],target,pm);p.update(coverage(pout[key],target));z['point_splat_sensitivity']=p;rec['arms'][key]=z;imgs[key]=matte(n,np.isfinite(d))
        held.append(rec);heldimgs.append(imgs);print('held',i,rec['mesh_common_pixels'],flush=True)
    def aggregate(rows,point=False):
        return {key:{k:mean([x['arms'][key]['point_splat_sensitivity' if point else 'noop'][k] if point else x['arms'][key][k] for x in rows if (x['arms'][key]['point_splat_sensitivity'][k] if point else x['arms'][key][k]) is not None]) for k in ['mae_mm','true_coverage','overdraw']} for key in ARMS}
    near=[held[i] for i in CFG['eval_near_held_indices']];near_sum=aggregate(near);point_sum=aggregate(near,True)
    B='B-contour-ellipse';D='D-multiview-high';C='C-front-high';H='H-multiview-low-high'
    gates={'local_relief': observed[D]['local_high_error']['mae_mm'] <= observed[B]['local_high_error']['mae_mm']*(1-CFG['primary_min_local_relief_gain']),
           'observed_noninferior':observed[D]['mae_mm']<=observed[B]['mae_mm']*(1+CFG['primary_max_observed_mae_regression']),
           'held_noninferior':near_sum[D]['mae_mm']<=near_sum[B]['mae_mm']*(1+CFG['primary_max_held_mae_regression']) if near_sum[D]['mae_mm'] is not None and near_sum[B]['mae_mm'] is not None else False,
           'held_coverage':near_sum[D]['true_coverage']>=near_sum[B]['true_coverage']-CFG['primary_max_held_coverage_loss'],
           'boundary_noninferior':observed[D]['semantic_boundary_step']['mae_mm']<=observed[B]['semantic_boundary_step']['mae_mm']*(1+CFG['primary_max_cross_layer_step_regression'])}
    result=dict(scope='Real HJT open front face single-valued loft; exact existing generated normals and oracle masks/camera; no hidden mesh or real production topology',config_sha256=frozen['config_sha256'],fit_freeze_sha256=sha(a.frozen/'freeze.json'),oracle_input_receipts=frozen['input_receipts'],observed_common_pixels=int(m.sum()),observed_local_pixels=int(lm.sum()),observed_mesh_common_pixels=int(common_mesh.sum()),observed=observed,held=held,held_near_mesh_equal_view_mean=near_sum,held_near_point_equal_view_mean=point_sum,base_diagnostics=frozen['base_diagnostics'],relief_diagnostics=frozen['relief_diagnostics'],gates=gates,passed=all(gates.values()),elapsed_eval_s=time.perf_counter()-start)
    dump(a.output/'result.json',result)
    # Ordinary actual matched coarse-mesh clay, same topology and camera, no true normal shading inherited.
    w=1450;tile=180;col=185;h=100+3*(tile+10)+230
    im=Image.new('RGB',(w,h),(21,25,32));dr=ImageDraw.Draw(im)
    fp='/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf';ff=ImageFont.truetype(fp,23);f=ImageFont.truetype(fp,14);small=ImageFont.truetype(fp,12)
    dr.text((12,8),'Q2/e10 | Contour loft + attenuated normal relief',font=ff,fill=(239,242,248))
    dr.text((12,39),'Real HJT source • same observed masks/cameras • one shared frontal mesh topology • actual geometric clay',font=f,fill=(191,203,216))
    names=['Actual source','Silhouette A','Absolute AI E','Contour base B','Front high C','3-view high D','3-view low+high H'];cols=['source']+ARMS
    for j,l in enumerate(names):dr.text((145+j*col,74),l,font=small,fill=(236,240,246))
    for i,(label,row) in enumerate([('Observed front',observed_imgs),('Held +22.5°',heldimgs[0]),('Held +15° / +20°',heldimgs[6])]):
        y=100+i*(tile+10);dr.text((8,y+tile//2),label,font=small,fill=(235,237,242))
        for j,key in enumerate(cols):im.paste(row[key].resize((tile,tile),Image.Resampling.LANCZOS),(145+j*col,y))
    y=100+3*(tile+10);dr.rounded_rectangle((12,y,w-12,h-12),radius=10,fill=(33,42,54))
    dr.text((24,y+11),'Actual error (mm; smaller is better)',font=f,fill=(234,240,248))
    for j,k in enumerate(ARMS):
        x=145+(j+1)*col;r=observed[k];dr.text((x,y+39),k.split('-')[0],font=f,fill=(221,228,238))
        dr.text((x,y+66),f"{r['mae_mm']:.2f}",font=ff,fill=(224,232,242))
        dr.text((x,y+100),f"{r['local_high_error']['mae_mm']:.2f}",font=ff,fill=(224,232,242))
        nr=near_sum[k];dr.text((x,y+134),f"{nr['mae_mm']:.2f}" if nr['mae_mm'] is not None else 'n/a',font=ff,fill=(224,232,242))
    for i,l in enumerate(['Observed depth','Local high freq.','Near held mesh']):dr.text((24,y+69+i*34),l,font=f,fill=(212,222,233))
    dr.text((24,y+176),f"Primary D vs B fixed gates: {sum(gates.values())}/{len(gates)} {'PASS' if result['passed'] else 'REJECT'} • Same coarse front topology {stats[B]['vertices']}V / {stats[B]['triangles']}T • no hidden skull or optical layer closure",font=f,fill=(186,219,238))
    im.save(a.output/'actual-contour-relief-comparison.jpg',quality=91)
    print(json.dumps(dict(observed={k:{'absolute':v['mae_mm'],'local':v['local_high_error'],'boundary':v['semantic_boundary_step'],'forehead':v['forehead_roughness'],'mesh_stats':v['mesh_stats']} for k,v in observed.items()},held_near=near_sum,gates=gates,passed=result['passed']),indent=2,allow_nan=False))
if __name__=='__main__':main()
