"""Post-freeze evaluator; never imported by fit. Source truth is evaluator-only."""
import argparse,json,time
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from fit import CFG,ARMS,sha,dump

def scalar(x): return float(x) if np.isfinite(x) else None
def mean(values): return float(np.mean(values)) if len(values) else None
def errors(d,t,m):
    e=np.abs(d[m].astype(float)-t[m])*1e3
    return dict(n=int(len(e)),mae_mm=mean(e),p95_mm=scalar(np.quantile(e,.95)) if len(e) else None)
def rel_oracle(d,t,m,comp):
    corrected=d.copy()
    for k in np.unique(comp[m]):
        k_mask=m&(comp==k); corrected[k_mask]+=np.median(t[k_mask]-d[k_mask])
    return errors(corrected,t,m)
def steps(d,t,m,labels):
    diff=[];same=[];cut=[]
    for a,b in [(np.s_[:,:-1],np.s_[:,1:]),(np.s_[:-1,:],np.s_[1:,:])]:
        ok=m[a]&m[b]
        aa,bb=t[a][ok],t[b][ok]
        settled=np.abs(aa-bb)>0.005
        e=np.abs((d[b][ok]-d[a][ok])-(bb-aa))*1e3
        diff.extend(e[settled]); s=labels[a][ok]==labels[b][ok]; same.extend(e[s]);cut.extend(e[~s])
    return dict(truth_step_gt_5mm_edges=len(diff),truth_step_error_mae_mm=mean(diff),same_label_edge_delta_mae_mm=mean(same),across_label_edge_delta_mae_mm=mean(cut))
def normal_from_depth(d,s):
    valid=np.isfinite(d);H,W=d.shape;delta_x=np.zeros_like(d);delta_y=np.zeros_like(d)
    both=valid[:,1:]&valid[:,:-1];g=(d[:,1:][both]-d[:,:-1][both])*s
    dxn=np.zeros(d.shape,np.int32);delta_x[:,:-1][both]+=g;delta_x[:,1:][both]+=g;dxn[:,:-1][both]+=1;dxn[:,1:][both]+=1
    both=valid[1:,:]&valid[:-1,:];g=(d[1:,:][both]-d[:-1,:][both])*s
    dyn=np.zeros(d.shape,np.int32);delta_y[:-1,:][both]+=g;delta_y[1:,:][both]+=g;dyn[:-1,:][both]+=1;dyn[1:,:][both]+=1
    dx=delta_x/np.maximum(dxn,1);dy=delta_y/np.maximum(dyn,1)
    n=np.stack([-dx,dy,np.ones_like(dx)],axis=-1);n/=np.maximum(np.linalg.norm(n,axis=-1,keepdims=True),1e-8)
    return n
def points(d,cam):
    W=cam['size'];s=cam['scale'];R=np.asarray(cam['R']);m=np.isfinite(d);y,x=np.where(m)
    q=np.c_[(x+.5-W/2)/s,(W/2-y-.5)/s,d[m]]; P=q@R
    N=normal_from_depth(d,s)[m]@R
    return P,N
def splat(P,N,cam):
    W=cam['size'];s=cam['scale'];R=np.asarray(cam['R']);q=P@R.T
    x=np.floor(q[:,0]*s+W/2).astype(int);y=np.floor(W/2-q[:,1]*s).astype(int)
    valid=(x>=0)&(x<W)&(y>=0)&(y<W)
    idx=(y[valid]*W+x[valid]);dq=q[valid,2];nq=N[valid]@R.T
    order=np.lexsort((np.arange(len(idx)),dq,idx));i=idx[order]; last=np.r_[i[1:]!=i[:-1],True] if len(i) else np.zeros(0,bool); take=order[last]
    out=np.full(W*W,np.nan,np.float32);normal=np.zeros((W*W,3),np.float32)
    out[idx[take]]=dq[take];normal[idx[take]]=nq[take]
    return out.reshape(W,W),normal.reshape(W,W,3)
def matte(n,m):
    light=np.asarray(CFG['shade_light_camera'],float);light/=np.linalg.norm(light)
    val=(.42+.58*np.clip(n@light,0,1)); color=np.asarray([226,222,214]); a=np.zeros(m.shape+(3,),np.uint8);a[:]=[35,39,47];a[m]=np.clip(val[m,None]*color,0,255).astype(np.uint8);return Image.fromarray(a)
def heat(d,t,m):
    e=np.zeros(t.shape,float);e[m]=np.minimum(np.abs(d[m]-t[m])*1e3/20,1)
    # fixed 0..20mm absolute-error diagnostic; no signed/raw depth output.
    c=np.stack([50+200*e,150*(1-e),180*(1-e)],axis=-1).astype(np.uint8);c[~m]=[35,39,47];return Image.fromarray(c)
def coverage(d,t):
    m=np.isfinite(d);tm=np.isfinite(t);both=m&tm;inter=int(both.sum())
    return dict(true_pixels=int(tm.sum()),pred_pixels=int(m.sum()),overlap_pixels=inter,true_coverage=float(inter/tm.sum()) if tm.any() else None,overdraw=float((m&~tm).sum()/m.sum()) if m.any() else None,iou=float(inter/(m|tm).sum()) if (m|tm).any() else None,own_intersection_error=errors(d,t,both))
def pct(before,after): return 1-after/before if before and after is not None else None
def main():
    p=argparse.ArgumentParser();p.add_argument('--dataset',required=True,type=Path);p.add_argument('--frozen',required=True,type=Path);p.add_argument('--output',required=True,type=Path);a=p.parse_args()
    assert a.output!=a.frozen; a.output.mkdir(parents=True,exist_ok=False)
    t=time.perf_counter();frozen=json.loads((a.frozen/'freeze.json').read_text());tr=json.loads((a.dataset/'truth_only'/'receipt.json').read_text())
    assert frozen['config_sha256']==sha(Path(__file__).with_name('config.json'))
    assert frozen['input_camera_manifest_sha256']==sha(a.dataset/'observations'/'cameras.json')
    assert frozen['fit_source_sha256']==sha(Path(__file__).with_name('fit.py'))
    train=[]; held=[]; world={arm:[] for arm in ARMS}; images={}
    for i,row in enumerate(frozen['rows']):
        rr=tr['groups']['train'][i]; path=a.dataset/'truth_only'/rr['name'];assert sha(path)==rr['truth_sha256']; truth=dict(np.load(path)); target=truth['depth_m']; common=truth['mask'].copy(); ds={}
        for arm,diag in row['arms'].items():
            path=a.frozen/diag['name'];assert sha(path)==diag['sha256']; q=dict(np.load(path));ds[arm]=q;common&=q['valid'];world[arm].append(points(q['depth_m'],row['camera']))
        rec=dict(camera=row['camera'],common_pixels=int(common.sum()),source_pixels=int(truth['mask'].sum()),arms={})
        imgs={'source':matte(truth['artist_normal'],truth['mask'])}
        errimgs={}
        for arm,q in ds.items():
            d=q['depth_m']; comp=q['component']; n=normal_from_depth(d,row['camera']['scale'])
            v=errors(d,target,common); v['relative_oracle_median_shift']=rel_oracle(d,target,common,comp);v['coverage']=coverage(d,target);v['steps']=steps(d,target,common,truth['labels']);v['part_errors']={str(k):errors(d,target,common&(truth['labels']==k)) for k in CFG['part_ids']}
            v['reconstructed_normal_angle_mae_deg']=mean(np.degrees(np.arccos(np.clip(np.einsum('ij,ij->i',n[common],truth['geom_normal'][common]),-1,1))))
            rec['arms'][arm]=v; imgs[arm]=matte(n,q['valid']);errimgs[arm]=heat(d,target,common)
        train.append(rec);images['train'+str(i)]=(imgs,errimgs)
    for arm,arr in world.items():world[arm]=(np.concatenate([v[0] for v in arr]),np.concatenate([v[1] for v in arr]))
    for i,rr in enumerate(tr['groups']['held']):
        path=a.dataset/'truth_only'/rr['name'];assert sha(path)==rr['truth_sha256']; q=dict(np.load(path)); target=q['depth_m']; common=q['mask'].copy(); ds={}
        for arm,(P,N) in world.items():
            ds[arm]=splat(P,N,rr['camera']);common&=np.isfinite(ds[arm][0])
        rec=dict(camera=rr['camera'],common_pixels=int(common.sum()),source_pixels=int(q['mask'].sum()),arms={})
        imgs={'source':matte(q['artist_normal'],q['mask'])};errs={}
        for arm,(d,n) in ds.items():
            mm=np.isfinite(d);v=errors(d,target,common); v.update(coverage(d,target));rec['arms'][arm]=v
            imgs[arm]=matte(n,mm);errs[arm]=heat(d,target,common)
        held.append(rec);images['held'+str(i)]=(imgs,errs)
    # Equal-weight camera means. Fixed informative near/mixed set, all arms on common pixels.
    near_ids=[0,1,6,7]
    def summary(rows):
        out={}
        for arm in ARMS:
            x=[r['arms'][arm] for r in rows]
            out[arm]=dict(mae_mm=mean([v['mae_mm'] for v in x if v['mae_mm'] is not None]),coverage=mean([c['true_coverage'] for v in x if (c:=v.get('coverage',v))['true_coverage'] is not None]),overdraw=mean([c['overdraw'] for v in x if (c:=v.get('coverage',v))['overdraw'] is not None]))
        return out
    st=summary(train);sh=summary([held[i] for i in near_ids]); A0,A1,B,C,D=ARMS
    bt=min([A0,A1],key=lambda k:st[k]['mae_mm']);bh=min([A0,A1],key=lambda k:sh[k]['mae_mm'])
    gates=dict(train_vs_best_silhouette=pct(st[bt]['mae_mm'],st[C]['mae_mm'])>=.25,train_vs_whole_normal=pct(st[B]['mae_mm'],st[C]['mae_mm'])>=.10,held_near_depth=pct(sh[bh]['mae_mm'],sh[C]['mae_mm'])>=.15,held_near_coverage=sh[C]['coverage']>=sh[bh]['coverage']-.03,held_near_overdraw=sh[C]['overdraw']<=sh[bh]['overdraw']+.03)
    result=dict(source_npz_sha256=tr['source_npz_sha256'],scope='Actual HJT Lumine visible open layered face+neck; exact normal maps are oracle input; locally integrated point estimates, no closed mesh or AI normal claim',config_sha256=frozen['config_sha256'],candidate_freeze_sha256=sha(a.frozen/'freeze.json'),train=train,held=held,near_ids=near_ids,train_equal_view_mean=st,held_near_equal_view_mean=sh,stronger_silhouette_train=bt,stronger_silhouette_held=bh,gates=gates,passed=all(gates.values()),fit_diagnostics=frozen['rows'],elapsed_eval_s=time.perf_counter()-t)
    dump(a.output/'result.json',result)
    # Ordinary matte source/candidate screenshots and fixed absolute-error diagnostic, downsampled.
    face=['source',A0,A1,B,C,D];labels=['Actual source','Hull front','Hull middle','Whole geom. normals','Split geom. normals','Split artist normals']
    selected=[('train0','Observed front 0°'),('train1','Observed oblique +45°'),('held0','Held +22.5°'),('held6','Held +15° / elev. +20°'),('held2','Held +67.5°')]
    size=176;W=164+len(face)*size;height=78+len(selected)*(size+8)+size+84
    board=Image.new('RGB',(W,height),(20,24,31));draw=ImageDraw.Draw(board)
    font='/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf';s12=ImageFont.truetype(font,12);s14=ImageFont.truetype(font,14);s24=ImageFont.truetype(font,24)
    draw.text((10,8),'Q2/e9  |  Real HJT face: geometry recovered from actual normals',font=s24,fill=(241,244,249))
    draw.text((10,40),'Known orthographic cameras • oracle true normals • original open face shell • no AI-normal inference',font=s14,fill=(191,199,211))
    for i,l in enumerate(labels): draw.text((164+i*size+4,63),l,font=s12,fill=(238,241,247))
    yy=78
    for key,lab in selected:
        draw.multiline_text((8,yy+size//2-16),lab,fill=(232,235,241),font=s14)
        for i,arm in enumerate(face):board.paste(images[key][0][arm].resize((size,size),Image.Resampling.LANCZOS),(164+i*size,yy))
        yy+=size+8
    draw.multiline_text((8,yy+size//2-20),'Observed front\nabs. depth error\n0–20 mm',font=s14,fill=(232,235,241))
    for i,arm in enumerate(face[1:],1):board.paste(images['train0'][1][arm].resize((size,size),Image.Resampling.LANCZOS),(164+i*size,yy))
    yy+=size+8
    draw.text((10,yy+3),f"Observed mean mm: "+' | '.join(f'{arm.split("-")[0]} {st[arm]["mae_mm"]:.2f}' for arm in ARMS),fill=(237,240,245),font=s14)
    draw.text((10,yy+23),f"Near/mixed held mean mm: "+' | '.join(f'{arm.split("-")[0]} {sh[arm]["mae_mm"]:.2f}' for arm in ARMS),fill=(237,240,245),font=s14)
    draw.text((10,yy+43),f"Fixed gates: {sum(gates.values())}/{len(gates)} {'PASS' if all(gates.values()) else 'REJECT'} • all candidates visible-surface point estimates • source HJT 10000007",fill=(225,233,243),font=s14)
    board.save(a.output/'actual-normal-depth-comparison.jpg',quality=91)
    print(json.dumps(dict(train=st,held_near=sh,gates=gates,passed=result['passed']),indent=2,allow_nan=False))
if __name__=='__main__':main()
