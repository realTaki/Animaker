"""Actual Manju native face evaluation: source curves, held annotations, GLB physical audit."""
import argparse,json,math,sys,time,collections
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from fit_native import CFG,sha,dump,glb_read,acc,node,rot,project,geom_normals
NAMES=['native_main_skin_and_common_collar','native_inner_eye_skin','native_R_shallow_optic','native_L_shallow_optic']
ARMS=['A-base','B-front','C-two-view']
def edges(F):return np.unique(np.sort(np.vstack([F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]]),axis=1),axis=0)
def contour(P,F,camera,Y):
    Q=project(P,camera);e=Q[edges(F)];dy=e[:,1,1]-e[:,0,1];out=[]
    for y in Y:
        k=(e[:,:,1].min(1)<=y)&(e[:,:,1].max(1)>=y)&(np.abs(dy)>1e-12)
        x=e[k,0,0]+(y-e[k,0,1])/dy[k]*(e[k,1,0]-e[k,0,0]);out.append([float(x.min()),float(x.max())] if len(x) else [np.nan,np.nan])
    return np.asarray(out)
def nearest2(a,b):
    d=np.diff(b,axis=0);v=a[:,None]-b[:-1];t=np.clip((v*d).sum(2)/np.maximum((d*d).sum(1),1e-20),0,1)
    return np.sqrt(((v-t[:,:,None]*d)**2).sum(2)).min(1)
def chart(P,F,xy):
    T=P[F];a=T[:,0,:2];b=T[:,1,:2]-a;c=T[:,2,:2]-a;det=b[:,0]*c[:,1]-b[:,1]*c[:,0]
    v=np.asarray(xy)[None,:,:]-a[:,None,:];u=(v[:,:,0]*c[:,None,1]-v[:,:,1]*c[:,None,0])/np.where(np.abs(det)>1e-12,det,1.)[:,None]
    w=(b[:,None,0]*v[:,:,1]-b[:,None,1]*v[:,:,0])/np.where(np.abs(det)>1e-12,det,1.)[:,None]
    hit=(u>=-1e-8)&(w>=-1e-8)&(u+w<=1+1e-8)&(np.abs(det)>1e-12)[:,None];ans=[]
    for j,x in enumerate(xy):
        k=np.flatnonzero(hit[:,j]);assert len(k);i=k[0];z=T[i,0,2]+u[i,j]*(T[i,1,2]-T[i,0,2])+w[i,j]*(T[i,2,2]-T[i,0,2]);ans.append([*x,z])
    return np.asarray(ans)
def face_turns(P,F):
    n=np.cross(P[F[:,1]]-P[F[:,0]],P[F[:,2]]-P[F[:,0]]);l=np.linalg.norm(n,axis=1);n/=np.maximum(l[:,None],1e-30);ed=np.sort(np.vstack([F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]]),axis=1);ids=np.tile(np.arange(len(F)),3);order=np.lexsort((ed[:,1],ed[:,0]));ed=ed[order];ids=ids[order];s=np.r_[0,np.flatnonzero((ed[1:]!=ed[:-1]).any(1))+1,len(ed)];cnt=np.diff(s);ii=s[:-1][cnt==2]
    a=np.degrees(np.arccos(np.clip(np.sum(n[ids[ii]]*n[ids[ii+1]],axis=1),-1,1)))
    return n,l,a,cnt
def clay(P,F,cam):
    W=cam['width'];H=cam['height'];Q=project(P,cam);N=geom_normals(P,F)@rot(cam).T
    fn=np.cross(P[F[:,1]]-P[F[:,0]],P[F[:,2]]-P[F[:,0]]);visible=fn@rot(cam)[2]>0
    z=np.full((H,W),-np.inf,float);rgb=np.zeros((H,W,3),np.uint8);rgb[:]=[34,38,45]
    light=np.array([-.32,.7,.8]);light/=np.linalg.norm(light)
    for k,(a,b,c) in enumerate(Q[F]):
        if not visible[k]:continue
        x0=max(0,math.floor(min(a[0],b[0],c[0])));x1=min(W-1,math.ceil(max(a[0],b[0],c[0])));y0=max(0,math.floor(min(a[1],b[1],c[1])));y1=min(H-1,math.ceil(max(a[1],b[1],c[1])))
        if x0>x1 or y0>y1:continue
        den=(b[1]-c[1])*(a[0]-c[0])+(c[0]-b[0])*(a[1]-c[1])
        if abs(den)<1e-10:continue
        X,Y=np.meshgrid(np.arange(x0,x1+1)+.5,np.arange(y0,y1+1)+.5);u=((b[1]-c[1])*(X-c[0])+(c[0]-b[0])*(Y-c[1]))/den;v=((c[1]-a[1])*(X-c[0])+(a[0]-c[0])*(Y-c[1]))/den;w=1-u-v
        zz=u*a[2]+v*b[2]+w*c[2];s=z[y0:y1+1,x0:x1+1];ok=(u>=-1e-8)&(v>=-1e-8)&(w>=-1e-8)&(zz>s)
        if ok.any():
            s[ok]=zz[ok];n=u[ok,None]*N[F[k,0]]+v[ok,None]*N[F[k,1]]+w[ok,None]*N[F[k,2]];n/=np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1e-12)
            q=(.42+.58*np.clip(n@light,0,1));rgb[y0:y1+1,x0:x1+1][ok]=np.uint8(q[:,None]*[232,225,215])
    return Image.fromarray(rgb)
def main():
    p=argparse.ArgumentParser();p.add_argument('--study',required=True,type=Path);p.add_argument('--frozen',required=True,type=Path);p.add_argument('--strict-gate',required=True,type=Path);p.add_argument('--output',required=True,type=Path);a=p.parse_args()
    t=time.perf_counter();D=a.study/'native-face-template';a.output.mkdir(parents=True,exist_ok=False);r=json.loads((a.frozen/'freeze.json').read_text())
    assert r['fit_sha256']==sha(Path(__file__).with_name('fit_native.py'));assert r['config_sha256']==sha(Path(__file__).with_name('config.json'))
    if not r.get('eligible') or not r.get('local_eligible'):
        out=dict(scope='Fixed map eligibility invalid; no candidate scored',fit_freeze_sha256=sha(a.frozen/'freeze.json'),eligibility=r,passed=False)
        dump(a.output/'result.json',out);return
    import importlib.util
    spec=importlib.util.spec_from_file_location('strict_gate_e10',str(a.strict_gate));gate=importlib.util.module_from_spec(spec);spec.loader.exec_module(gate)
    o=json.load(open(a.study/'registered-cameras.json'));assert sha(a.study/'registered-cameras.json')==CFG['source_camera_sha256'];cams=o['frames'];cams['40']=json.load(open(D/'hrnet-f040-camera.json'))
    for c in cams.values():c.update(width=310,height=360,pxPerH=264)
    original=dict(np.load(D/'aperture.npz'));P0=original['P'].astype(np.float32).astype(float);Fs=[original[k]for k in ['S','C','E0','E1']];F=np.vstack(Fs);n0,ar0,turn0,cnt0=face_turns(P0,F)
    g0,b0=glb_read(D/'native-face.glb');assert sha(D/'native-face.glb')==CFG['base_glb_sha256']
    hand=json.load(open(D/'hrnet-held-manual.json'));labels=hand['labels'];refK=json.load(open(D/'hrnet-fit-receipt.json'))['arms']['base']['landmarkWorldH'];K0=np.asarray(refK,float);assert K0.shape==(12,3)
    # The original source-authored physical chart provides exact unchanged mouth UV coordinates.
    mouthXY=K0[9:11,:2];baseM=chart(P0,Fs[0],mouthXY);assert np.max(np.abs(baseM[:,2]-K0[9:11,2]))<1e-6
    Pset={'A-base':P0};results={};curves={};visual={}
    for arm in ARMS:
        file=D/'native-face.glb' if arm=='A-base' else a.frozen/(arm+'.glb')
        if arm!='A-base':
            meta=r['arms'][arm];assert sha(file)==meta['glb_sha256'];p=a.frozen/(arm+'.npz');assert sha(p)==meta['npz_sha256'];candidate=dict(np.load(p));P=candidate['P'].astype(float);assert np.array_equal(candidate['F'],F) and np.array_equal(P[candidate['support']==0],P0[candidate['support']==0]);Pset[arm]=P
        P=Pset[arm];g,b=glb_read(file);phys={}
        for j,name in enumerate(NAMES):
            pr=node(g,name);old=node(g0,name);ids=np.unique(Fs[j]);pos=acc(g,b,pr['attributes']['POSITION']);nr=acc(g,b,pr['attributes']['NORMAL'])
            assert np.array_equal(pos,P[ids].astype(np.float32))
            ix=acc(g,b,pr['indices']).reshape(-1,3);assert np.array_equal(ix,acc(g0,b0,old['indices']).reshape(-1,3))
            uv=acc(g,b,pr['attributes']['TEXCOORD_0']);assert np.array_equal(uv,acc(g0,b0,old['attributes']['TEXCOORD_0']))
            unchangedpos=np.array_equal(pos,acc(g0,b0,old['attributes']['POSITION']));unchangednormal=np.array_equal(nr,acc(g0,b0,old['attributes']['NORMAL']))
            if j>0:assert unchangedpos and unchangednormal
            phys[name]=dict(positions=len(pos),position_exact=bool(unchangedpos),normal_exact=bool(unchangednormal),index_uv_exact=True)
        assert g['materials']==g0['materials'] and g['textures']==g0['textures'] and g['images']==g0['images']
        for img in g['images']:
            vv=g['bufferViews'][img['bufferView']];s=vv.get('byteOffset',0);l=vv['byteLength'];assert b[s:s+l]==b0[s:s+l]
        n,ar,turn,cnt=face_turns(P,F);strict=len(gate.exact(P,F,np.ones(len(F),bool)))
        groups=[(P,ff)for ff in Fs]
        pairs={f'{i}:{j}':len(gate.cross_exact(*groups[i],*groups[j])) for i in range(4) for j in range(i+1,4)}
        profile={};curves[arm]={}
        for f in CFG['held_profile_frames']:
            c=cams[str(f)];path=a.study/'source'/f'whole-f{f:03d}.png';assert sha(path)==c['wholeMaskSha256'];m=np.asarray(Image.open(path))>128
            y=np.arange(round(c['crownTopRow']+(1-CFG['profile_H_range'][1])*264),round(c['crownTopRow']+(1-CFG['profile_H_range'][0])*264)+1,CFG['profile_stride_px'])
            j=0 if c['yaw']>0 else 1
            x=np.array([np.flatnonzero(m[i]).min() if j==0 else np.flatnonzero(m[i]).max()+1 for i in y]);cc=contour(P,F,c,y)[:,j];assert np.isfinite(cc).all()
            aa=np.c_[x,y];bb=np.c_[cc,y];ee=np.r_[nearest2(aa,bb),nearest2(bb,aa)]
            profile[str(f)]=dict(rows=len(y),row_x_mae_px=float(np.abs(x-cc).mean()),symmetric_curve_mae_px=float(ee.mean()),p95_px=float(np.quantile(np.abs(x-cc),.95)))
            curves[arm][str(f)]=(aa,bb)
        K=K0.copy();K[9:11]=chart(P,Fs[0],mouthXY)
        landmark={}
        for f,xy in hand['frames'].items():
            pred=project(K,cams[f])[:,:2];err={labels[i]:float(np.linalg.norm(pred[i]-u)) for i,u in enumerate(xy) if u is not None}
            landmark[f]=dict(all_mae_px=float(np.mean(list(err.values()))),mouth_mae_px=float(np.mean([err['mouthL'],err['mouthR']])),errors_px=err)
        shared=np.unique(np.r_[original['common'],original['rim0'],original['rim1']])
        results[arm]=dict(glb_sha256=sha(file),P_exact_outside=bool(np.array_equal(P[np.asarray(candidate['support']==0) if arm!='A-base' else np.ones(len(P),bool)],P0[np.asarray(candidate['support']==0) if arm!='A-base' else np.ones(len(P),bool)])),shared_position_exact=bool(np.array_equal(P[shared],P0[shared])),xy_exact=bool(np.array_equal(P[:,:2],P0[:,:2])),topology_exact=True,material_texture_exact=True,primitive_receipt=phys,V=len(P),T=len(F),boundary_edges=int((cnt==1).sum()),nonmanifold_edges=int((cnt>2).sum()),strict_self=strict,strict_pairs=pairs,degenerate=int((ar<=1e-12).sum()),front_flip=int((n[:,2]<=0).sum()),edge_increases_over10=int((turn-turn0>10.).sum()),dihedral_p95_deg=float(np.quantile(turn,.95)),profile=profile,profile_mean_px=float(np.mean([v['row_x_mae_px']for v in profile.values()])),held_landmarks=landmark,held_landmark_mean_px=float(np.mean([v['all_mae_px']for v in landmark.values()])),held_mouth_mean_px=float(np.mean([v['mouth_mae_px']for v in landmark.values()])))
        visual[arm]={f:clay(P,F,cams[str(f)]) for f in [0,40,42,210,86,176]}
    A=results['A-base'];C=results['C-two-view'];gates=dict(profile_gain=C['profile_mean_px']<=A['profile_mean_px']*(1-CFG['min_profile_gain']),held_mouth=C['held_mouth_mean_px']<=A['held_mouth_mean_px']+CFG['max_mouth_regression_px'],held_all_landmarks=C['held_landmark_mean_px']<=A['held_landmark_mean_px']+CFG['max_global_landmark_regression_px'],physical=C['P_exact_outside'] and C['shared_position_exact'] and C['xy_exact'] and C['topology_exact'] and C['material_texture_exact'] and C['strict_self']==0 and sum(C['strict_pairs'].values())==0 and C['degenerate']==0 and C['front_flip']==0 and C['nonmanifold_edges']==0,local_dihedral=C['edge_increases_over10']<=CFG['max_new_dihedral_10deg_edges'])
    res=dict(scope='Actual independently authored Manju native anterior shape; approximate fixed video cameras; independently acquired generated normals; no HJT source geometry or true metric geometry',fit_freeze_sha256=sha(a.frozen/'freeze.json'),strict_gate_sha256=sha(a.strict_gate),held_manual_sha256=sha(D/'hrnet-held-manual.json'),base_landmark_receipt_sha256=sha(D/'hrnet-fit-receipt.json'),results=results,gates=gates,numeric_pass=all(gates.values()),visual_review_required=True,elapsed_s=time.perf_counter()-t)
    dump(a.output/'result.json',res)
    # Actual ordinary software-clay from exported candidate geometry; profile overlay actual 2D source curve vs actual projected mesh.
    W=1060;tilew=250;tileh=290;H=82+4*(tileh+8)+135;board=Image.new('RGB',(W,H),(21,25,32));dr=ImageDraw.Draw(board);font='/usr/share/fonts/opentype/urw-base35/NimbusSans-Regular.otf';ff=ImageFont.truetype(font,23);f=ImageFont.truetype(font,13)
    dr.text((12,8),'Q2/e10 | Original Manju semantic cage + bounded normal residual',font=ff,fill=(232,238,246))
    dr.text((12,42),'Fixed actual source cameras • actual projected clay mesh • orange source curve, cyan candidate profile • no hidden source depth',font=f,fill=(201,213,226))
    for j,x in enumerate(['Actual video source','Original A','Front-only B','Two-view C']):dr.text((24+j*(tilew+7),66),x,font=f,fill=(239,242,247))
    for row,fr in enumerate([0,210,86,176]):
        yy=82+row*(tileh+8);src=D/'source-f040.png' if fr==40 else a.study/'source'/f'crop-f{fr:03d}.png';raw=Image.open(src).convert('RGB')
        imgs=[raw]+[visual[arm][fr].copy()for arm in ARMS]
        if fr in CFG['held_profile_frames']:
            for k,arm in enumerate(ARMS,1):
                aa,bb=curves[arm][str(fr)];di=ImageDraw.Draw(imgs[k]);di.line([tuple(x)for x in aa],fill=(244,173,70),width=2);di.line([tuple(x)for x in bb],fill=(60,211,223),width=2)
            d0=ImageDraw.Draw(imgs[0]);aa,_=curves['A-base'][str(fr)];d0.line([tuple(x)for x in aa],fill=(244,173,70),width=2)
        for j,img in enumerate(imgs):
            xx=24+j*(tilew+7);board.paste(img.resize((tilew,tileh),Image.Resampling.LANCZOS),(xx,yy));ImageDraw.Draw(board).text((xx+4,yy+4),f'f{fr}',font=f,fill=(242,238,230) if j else (25,26,28))
    y=82+4*(tileh+8)
    for i,(arm,v) in enumerate(results.items()):
        dr.text((24,y+i*27),f"{arm:11s} profile {v['profile_mean_px']:.3f}px | mouth {v['held_mouth_mean_px']:.3f}px | all landmarks {v['held_landmark_mean_px']:.3f}px | strict {v['strict_self']}",font=f,fill=(231,237,245))
    dr.text((24,y+90),f"Fixed numeric gates {sum(gates.values())}/{len(gates)} {'PASS' if res['numeric_pass'] else 'REJECT'} | visual independent review required | no 3D source GT",font=f,fill=(199,224,240))
    board.save(a.output/'actual-native-relief-comparison.jpg',quality=91)
    print(json.dumps({k:{x:v[x]for x in ('glb_sha256','profile_mean_px','held_mouth_mean_px','held_landmark_mean_px','strict_self','strict_pairs','edge_increases_over10')}for k,v in results.items()},indent=2));print('gates',gates)
if __name__=='__main__':main()
