"""One actual archived Q10/e3 offline source-only qualification and matched outline comparison."""
from pathlib import Path
import argparse, datetime, hashlib, json, math, resource, time
import numpy as np
from scipy import ndimage as ndi
from PIL import Image, ImageDraw, ImageFont

ROOT=Path(__file__).parent
I=ROOT/'input'
H=lambda b:hashlib.sha256(b).hexdigest()
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(name):return json.loads((I/name).read_text())
def save(path,data):
    with path.open('x')as f:json.dump(data,f,indent=2,allow_nan=False);f.write('\n')
def count(x):return int(np.count_nonzero(x))
def rate(c,n):return float(c/n) if n else None
def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def mem():return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
def slices(axis):
    a,b=[slice(None)]*2,[slice(None)]*2;a[axis]=slice(None,-1);b[axis]=slice(1,None)
    return tuple(a),tuple(b)
def along(x,axis,sl):
    s=[slice(None)]*x.ndim;s[axis]=sl;return x[tuple(s)]

def residual(owner,z,axis):
    """Conservative valid same-native-owner one-step signed depth predictions."""
    a,b=slices(axis);d=z[b]-z[a];same=(owner[a]==owner[b])&(owner[a]>0)
    raw=np.abs(d);q=raw.copy()
    # Pair i predicted from pair i-1 (same owner in both adjacent pairs).
    target=along(q,axis,slice(1,None))
    support=along(same,axis,slice(1,None))&along(same,axis,slice(None,-1))
    dl=along(d,axis,slice(1,None))-along(d,axis,slice(None,-1))
    target[:]=np.where(support,np.minimum(target,np.abs(dl)),target)
    # Pair i predicted from pair i+1 (same owner in both adjacent pairs).
    target=along(q,axis,slice(None,-1))
    support=along(same,axis,slice(None,-1))&along(same,axis,slice(1,None))
    dr=along(d,axis,slice(None,-1))-along(d,axis,slice(1,None))
    target[:]=np.where(support,np.minimum(target,np.abs(dr)),target)
    assert np.all(q<=raw)
    return q

def unit_checks():
    z=np.array([[0.,1.,2.,3.]])
    o=np.ones(z.shape,dtype=int)
    assert np.array_equal(residual(o,z,1),[[0.,0.,0.]])
    assert np.array_equal(residual(o,np.array([[0.,0.,2.,2.]]),1),[[0.,2.,0.]])
    assert np.array_equal(residual(np.array([[1,1,2,2]]),z,1),[[1.,1.,1.]])
    assert np.array_equal(residual(np.array([[1,1]]),np.array([[1.,3.]]),1),[[2.]])
    assert np.array_equal(residual(o.T,z.T,0),[[0.],[0.],[0.]])
    assert np.array_equal(residual(o,-z,1),[[0.,0.,0.]])
    # Pair with one valid same-owner side extrapolates; cross-owner pair does not.
    assert np.array_equal(residual(np.array([[1,1,1,2]]),z,1),[[0.,0.,1.]])
    return 7

def verify_input():
    m=read('TRANSFER-MANIFEST.json')
    assert sha(I/'TRANSFER-MANIFEST.json')=='066584b39e521bd7e826e0963116fd2d1383860e58a0374f064eff02897b391e'
    for name,v in m['files'].items():
        p=I/name;assert p.stat().st_size==v['size'] and sha(p)==v['sha256'],name
    raw=sum(n.endswith('.npz')for n in m['files']);assert raw==21
    q=read('gbuffer-qualification.json');assert q['actualAllQualified']
    assert sha(I/'selective_outline.py')=='d1581c8e33888343b690c228655dfb0bd6cef58d1823bb28963b31be16e61248'
    assert sha(I/'evaluation/result.json')=='6b5f18988f29c6123fd131adb5556044caf07fc2c82f411820eccc7b9fe7add1'
    assert sha(I/'helper-parity.json')=='5d5815eae99242a71a6ffcc6d3202221d86ecbe1f8eafabc5e2050e16dc5b27b'
    return m,q

def frame(folder,row,q,receipt):
    c=row['sourceCase'];k=c['id'];s=q['roles'][c['role']];cam=row['actualCamera']
    assert cam['fineResolution']==640 and cam['spanM']>0
    f=I/folder/(k+'.npz');assert sha(f)==receipt['actualFrameNPZSHA256'][k],k
    with np.load(f,allow_pickle=False)as ar:
        assert set(ar.files)=={'color','owner','depth','normal'}
        a={x:ar[x] for x in ar.files}
    assert all(x.shape==(640,640,4) and x.dtype==np.uint8 for x in a.values())
    # Original capture-gbuffers.py vertically flips lower-left raw GL framebuffer before NPZ; invert that exact storage-only flip for original raw byte SHA.
    array_hashes={k0:H(x[::-1].tobytes()) for k0,x in a.items()}
    assert array_hashes==row['actualGBufferHashes'],(k,'raw rgba array hash mismatch')
    owner=a['owner'][:,:,0].astype(int)+256*a['owner'][:,:,1].astype(int)
    v=a['depth'].astype(float);dep=v[:,:,0]/256+v[:,:,1]/65536+v[:,:,2]/16777216+v[:,:,3]/(255*16777216)
    z=cam['near']+dep*(cam['far']-cam['near'])
    n=a['normal'][:,:,:3].astype(float)/127.5-1.;n/=np.maximum(np.linalg.norm(n,axis=-1,keepdims=True),1e-20)
    valid=owner>0;meta={x['ownerID']:x for x in s['actualSemanticGroups']}
    known=bool(set(np.unique(owner).tolist())-{0}<=set(meta))
    head=valid&np.isin(owner,[i for i,x in meta.items()if x['group']!='context'])
    prot=valid&np.isin(owner,[i for i,x in meta.items()if x['protected']])
    opt=valid&np.isin(owner,[i for i,x in meta.items()if x['group']in ['optical','mouth']])
    roi=ndi.distance_transform_edt(~head)<=8;roi[[0,-1]]=False;roi[:,[0,-1]]=False
    assert known and np.array_equal(valid,dep<.999) and np.all(a['color'][~valid,:3]==[247,244,238]) and head.any()
    assert np.isfinite(z).all() and np.isfinite(n).all() and np.all(np.abs(np.linalg.norm(n[valid],axis=-1)-1)<=1e-4)
    assert s['actualHeadSkinHeightM']>0
    h=s['actualHeadSkinHeightM'];pitch=cam['spanM']/cam['fineResolution']
    return c,owner,z,n,prot,opt,roi,a['color'],h,pitch,head

def pair_parts(owner,z,n,prot,h,axis,mode):
    a,b=slices(axis);va,vb=owner[a]>0,owner[b]>0;both=va&vb
    raw=np.abs(z[b]-z[a]);different=owner[a]!=owner[b];p=prot[a]|prot[b]
    nd=(n[a]*n[b]).sum(-1)<np.cos(np.radians(50))
    d=raw if mode=='B' else residual(owner,z,axis)
    depth=both&((d>.02*h)|(~p&(d>.01*h)))
    normal=both&~p&nd&(different|(raw>.0025*h))
    edge=(va^vb)|depth|normal
    return a,b,edge,depth,normal,both&different

def detector(owner,z,n,prot,roi,h,mode):
    t=time.perf_counter();out=np.zeros(owner.shape,bool);details=[]
    for axis in (0,1):
        a,b,edge,depth,normal,cross=pair_parts(owner,z,n,prot,h,axis,mode)
        out[a]|=edge;out[b]|=edge;details.append((edge,depth,normal,cross))
    out=ndi.binary_dilation(out,iterations=1)&roi
    return out,details,time.perf_counter()-t

def witnesses(owner,z,n,roi,h,pitch,axis):
    a,b=slices(axis);d=z[b]-z[a];same=(owner[a]>0)&(owner[a]==owner[b]);bothroi=roi[a]&roi[b]
    p=n[a];q=n[b];dot=(p*q).sum(-1);nz0=p[...,2];nz1=q[...,2]
    safe=same&bothroi&(np.abs(nz0)>=.2)&(np.abs(nz1)>=.2)
    # +image row = -camera Y; +column = +camera X. Depth increases away,
    # camera-view normal Z points toward camera; n*deltaP=0 -> correct depth sign.
    coord=1 if axis==0 else 0;sgn=-1. if axis==0 else 1.
    p0=np.divide(sgn*pitch*p[...,coord],nz0,out=np.zeros_like(d),where=safe)
    p1=np.divide(sgn*pitch*q[...,coord],nz1,out=np.zeros_like(d),where=safe)
    r0=d-p0;r1=d-p1
    smooth=safe&(dot>=np.cos(np.radians(5)))&(np.maximum(np.abs(r0),np.abs(r1))<=.002*h)
    step=safe&(dot>=np.cos(np.radians(10)))&(np.minimum(np.abs(r0),np.abs(r1))>.01*h)&((r0*r1)>0)
    assert not np.any(smooth&step)
    support=np.zeros_like(same)
    v=along(same,axis,slice(1,None))&along(same,axis,slice(None,-1))
    along(support,axis,slice(1,None))[:]|=v;along(support,axis,slice(None,-1))[:]|=v
    return smooth,step,same&bothroi,safe,support

def source_pairs(data):
    c,o,z,n,p,opt,roi,col,h,pitch,head=data
    counts={}
    for axis in (0,1):
        smooth,step,same,safe,support=witnesses(o,z,n,roi,h,pitch,axis)
        _,_,edge,depth,norm,cross=pair_parts(o,z,n,p,h,axis,'B')
        e={'sameOwnerPairs':count(same),'planeQualifiedNonGrazingPairs':count(safe),'sameOwnerSupportPairs':count(same&support),'planeSmoothPairs':count(smooth),'planeStepPairs':count(step),'baselineSmoothDepthPairs':count(smooth&depth),'baselineStepLinePairs':count(step&edge)}
        for k,x in e.items():counts[k]=counts.get(k,0)+x
    return counts

def true_edges(o,z,h,roi):
    v=o>0;ex=np.zeros(v.shape,bool);must=np.zeros_like(ex);may=np.zeros_like(ex)
    for axis in (0,1):
        a,b=slices(axis);va,vb=v[a],v[b];both=va&vb;d=z[a]-z[b]
        ex[a]|=va&~vb;ex[b]|=vb&~va
        must[a]|=both&(d<-.02*h);must[b]|=both&(d>.02*h)
        may[a]|=both&(d<-.005*h);may[b]|=both&(d>.005*h)
    for x in (ex,must,may):x[[0,-1]]=False;x[:,[0,-1]]=False
    return ex&roi,must&roi,may|ex

def width(ink,figure,contour):
    if not contour.any():return None
    _,idx=ndi.distance_transform_edt(~contour,return_indices=True)
    yy,xx=np.where(ink&~figure);cy,cx=idx[0][yy,xx],idx[1][yy,xx]
    reach=np.zeros(figure.shape);np.maximum.at(reach,(cy,cx),np.hypot(yy-cy,xx-cx))
    w=ndi.maximum_filter(reach,3)[contour]/2
    return [float(v)for v in np.percentile(w,[10,50,90])] if len(w) else None

def overlay(col,mask):
    rgb=col.copy();rgb[mask,:3]=np.rint(.12*rgb[mask,:3]+.88*np.array([30,29,40])).astype('u1')
    assert np.array_equal(rgb[~mask],col[~mask])
    return rgb

def metrics(ink,col,o,opt,p,ex,must,far,zone,cross,t):
    cover=ndi.distance_transform_edt(~ink)<=4;false=ink&far
    w=width(ink,o>0,ex)
    out={'actualInkPxFine':count(ink),'actualExteriorTruePx':count(ex),'actualExteriorMissingPx':count(ex&~cover),
         'actualInternalTruePx':count(must),'actualInternalMissingPx':count(must&~cover),
         'actualFalseInkPxFine':count(false),'actualFalseOpticalMouthZonePxFine':count(false&zone),
         'actualAugmentedInkOnVisibleOpticalMouthOwnerPxFine':count(ink&opt),'actualAugmentedInkOnAllProtectedOwnerPxFine':count(ink&p),
         'ownerTransitionTruePx':count(cross),'ownerTransitionMissingPx':count(cross&~cover),
         'actualOutsideWidthP10P50P90OutputPx':w,'actualDetectorWallSeconds':t}
    out['exteriorRecall']=rate(out['actualExteriorTruePx']-out['actualExteriorMissingPx'],out['actualExteriorTruePx'])
    out['legacyRawDepthRecall']=rate(out['actualInternalTruePx']-out['actualInternalMissingPx'],out['actualInternalTruePx'])
    out['ownerTransitionRecall']=rate(out['ownerTransitionTruePx']-out['ownerTransitionMissingPx'],out['ownerTransitionTruePx'])
    rgb=overlay(col,ink);out['actualOriginalNativeRGBAOutsideInkExact']=bool(np.array_equal(rgb[~ink],col[~ink]))
    return out,rgb

def add(d,k,x):d[k]=d.get(k,0)+count(x)
def aggregate(rows):
    p={k:sum(r['pairs'][k]for r in rows)for k in rows[0]['pairs']}
    out={'pairs':p,'nCases':len(rows)}
    exclude={'actualDetectorWallSeconds','actualOutsideWidthP10P50P90OutputPx','actualOriginalNativeRGBAOutsideInkExact'}
    for a in ('B','C'):
        ars=[r['arms'][a]for r in rows]
        keys=[k for k,v in ars[0].items() if isinstance(v,int) and not isinstance(v,bool) and k not in exclude]
        s={k:sum(x[k]for x in ars)for k in keys}
        for k,n0,m0 in [('exteriorRecall','actualExteriorTruePx','actualExteriorMissingPx'),('legacyRawDepthRecall','actualInternalTruePx','actualInternalMissingPx'),('ownerTransitionRecall','ownerTransitionTruePx','ownerTransitionMissingPx')]:
            s[k]=rate(s[n0]-s[m0],s[n0])
        s['detectorMedianMs']=1000*float(np.median([x['actualDetectorWallSeconds']for x in ars]))
        s['medianOutsideWidthOutputPx']=float(np.median([x['actualOutsideWidthP10P50P90OutputPx'][1]for x in ars]))
        out[a]=s
    return out

def board(path,tiles,tot,gates):
    font=ImageFont.load_default(size=13);big=ImageFont.load_default(size=22);small=ImageFont.load_default(size=12)
    w=1020; cell=230; rowh=205; im=Image.new('RGB',(w,4*rowh+135),'white');d=ImageDraw.Draw(im)
    d.text((18,10),'Q10/e3: exact captured roles, old depth vs same-owner slope residual',font=big,fill='#161822')
    for i,title in enumerate(['Native (unchanged)','B: published raw depth','C: slope residual','Removed B-only ink (red)']):
        d.text((70+i*235,48),title,font=font,fill='#27293d')
    for j,(id,imgs) in enumerate(tiles):
        y=71+j*rowh;d.text((8,y+3),id,font=small,fill='#161822')
        for k,a in enumerate(imgs):
            x=70+k*235;z=Image.fromarray(a).convert('RGB');z.thumbnail((cell,178),Image.Resampling.LANCZOS)
            im.paste(z,(x+(cell-z.width)//2,y+17+(178-z.height)//2))
    p=tot['pairs'];b=tot['B'];c=tot['C'];y=4*rowh+76
    d.text((18,y),f"Plane-consistent depth pairs B -> C: {p['B_smoothDepth']} -> {p['C_smoothDepth']} | plane-step supported line pairs: {p['B_stepLine']} -> {p['C_stepLine']}",font=font,fill='#161822')
    d.text((18,y+21),f"Exterior recall {b['exteriorRecall']:.4f} -> {c['exteriorRecall']:.4f} | legacy raw strong-depth recall {b['legacyRawDepthRecall']:.4f} -> {c['legacyRawDepthRecall']:.4f} | gates {sum(gates.values())}/{len(gates)}",font=font,fill='#161822')
    d.text((18,y+42),'Same-owner plane witnesses and legacy raw-dz scores are proxies, not authored artistic/triangle truth. Fixed historical views.',font=small,fill='#52546b')
    im.save(path,quality=90)

def run(phase):
    started=time.perf_counter();m,qual=verify_input();tests=unit_checks();q=read('source-qualification.json')
    if phase=='qualify':
        rec=read('qualify-render/receipt.json');res=[]
        assert len(rec['records'])==2
        for row in rec['records']:
            data=frame('qualify-render',row,q,rec)
            res.append({'sourceCase':data[0],'sourceOnlyWitnessCensus':source_pairs(data),'noCandidateComputed':True})
        save(ROOT/'source-qualification-slope.json',{'scope':'Actual two original rest G-buffer frames, owner/plane label census and exact input hashes only; no paired C scoring or new source images.','utc':utc(),'originalRestQualificationTrue':bool(qual['actualAllQualified']),'rawInputHashesVerified':21,'unitChecks':tests,'cases':res,'elapsedS':time.perf_counter()-started,'maxRSSKiB':mem()})
        print('source-only qualification',[(x['sourceCase']['id'],x['sourceOnlyWitnessCensus'])for x in res])
        return
    assert (ROOT/'source-qualification-slope.json').is_file()
    # Exact prior helper imported locally from authorized repository bytes, not a renderer.
    import sys
    sys.path.insert(0,str(I));from selective_outline import selective_outline_mask
    rec=read('held-render/receipt.json');old=read('evaluation/result.json');par=read('helper-parity.json')
    expected={x['id']:x for x in par['actualCases']};oldrows={r['id']:r for r in old['results']}
    assert len(rec['records'])==len(expected)==len(oldrows)==19
    frames=[];temporal=[];prior=None;tiles=[]
    chosen=['Willow-static-3','Pilot-static-3','Willow-blink-2','Pilot-authored-blink-2']
    for row in rec['records']:
        c,o,z,n,p,opt,roi,col,h,pitch,head=frame('held-render',row,q,rec);k=c['id']
        B,bd,tb=detector(o,z,n,p,roi,h,'B');assert np.array_equal(B,selective_outline_mask(o,z,n,p,roi,h))
        assert H(B.tobytes())==expected[k]['maskSHA256'],k
        C,cd,tc=detector(o,z,n,p,roi,h,'C');assert not np.any(C&~B)
        ps={};cx=np.zeros_like(B);normalExact=True;crossExact=True;directSubset=True
        for axis in (0,1):
            a,b=slices(axis);be,bdep,bnormal,cross=bd[axis];ce,cdep,cnormal,ccross=cd[axis]
            smooth,step,same,safe,support=witnesses(o,z,n,roi,h,pitch,axis)
            normalExact &= np.array_equal(bnormal,cnormal)
            crossExact &= np.array_equal(cross,ccross) and np.array_equal(be[cross],ce[cross])
            directSubset &= not np.any(ce&~be)
            cr=cross&roi[a]&roi[b];cx[a]|=cr;cx[b]|=cr
            for name,mask in [('sameOwnerPairs',same),('planeQualifiedNonGrazingPairs',safe),('sameOwnerSupportPairs',same&support),('planeSmoothPairs',smooth),('planeStepPairs',step),('B_smoothDepth',smooth&bdep),('C_smoothDepth',smooth&cdep),('B_stepLine',step&be),('C_stepLine',step&ce),('removedDirectDepth',bdep&~cdep&roi[a]&roi[b]),('removedDirectLine',be&~ce&roi[a]&roi[b]),('crossOwnerPairs',cr),('B_crossLine',cr&be),('C_crossLine',cr&ce),('B_normalCue',bnormal&roi[a]&roi[b]),('C_normalCue',cnormal&roi[a]&roi[b])]:
                add(ps,name,mask)
        assert normalExact and crossExact and directSubset
        ex,must,may=true_edges(o,z,h,roi);far=ndi.distance_transform_edt(~may)>8
        zone=ndi.distance_transform_edt(~opt)<=.04*c['headPx']*2 if opt.any()else np.zeros_like(opt)
        bm,br=metrics(B,col,o,opt,p,ex,must,far,zone,cx,tb);cm,crg=metrics(C,col,o,opt,p,ex,must,far,zone,cx,tc)
        # Prior exact registered count fields plus width (legacy raw proxy), no rescoring of original arm A.
        oldb=oldrows[k]['arms']['B'];compare=[x for x,v in bm.items() if x in oldb and isinstance(v,int) and not isinstance(v,bool)]
        assert len(compare)==9,(k,compare)
        for x in compare:assert bm[x]==oldb[x],(k,x,bm[x],oldb[x])
        assert bm['actualOutsideWidthP10P50P90OutputPx']==oldb['actualOutsideWidthP10P50P90OutputPx'],k
        if c.get('temporal'):
            if prior is not None:
                oo,oz,on,ob,oc,prev=prior;both=(o>0)&(oo>0)
                changed=(o!=oo)|(both&(np.abs(z-oz)>.001*h))|(both&((n*on).sum(-1)<np.cos(np.radians(5))))
                support=ndi.binary_dilation(changed,iterations=4)
                temporal.append({'from':prev,'to':k,'sourceSupportPx':count(support),'B':count((B^ob)&~support),'C':count((C^oc)&~support)})
            prior=(o,z,n,B,C,k)
        if k in chosen:
            yy,xx=np.where(roi);loy,hiy=max(0,int(yy.min())-5),min(o.shape[0],int(yy.max())+6)
            lox,hix=max(0,int(xx.min())-5),min(o.shape[1],int(xx.max())+6)
            crop=lambda a:a[loy:hiy,lox:hix].copy()
            removed=col.copy();removed[B&~C,:3]=np.array([220,35,50],dtype=np.uint8)
            tiles.append((k,[crop(col),crop(br),crop(crg),crop(removed)]))
        frames.append({'id':k,'role':c['role'],'sourceCase':c,'pairs':ps,'arms':{'B':bm,'C':cm},'baselineMaskSHA256':H(B.tobytes()),'candidateMaskSHA256':H(C.tobytes()),'baselineOriginalIntegerFieldsExact':len(compare),'normalBranchExact':bool(normalExact),'crossOwnerDirectExact':bool(crossExact),'candidateSubset':True,'removedFinalInkPxFine':count(B&~C)})
        print(k,'smooth depth',ps['B_smoothDepth'],ps['C_smoothDepth'],'plane step',ps['B_stepLine'],ps['C_stepLine'],'removed final',count(B&~C),flush=True)
    tot=aggregate(frames);roles={role:aggregate([r for r in frames if r['role']==role])for role in q['roles']}
    P=tot['pairs'];B=tot['B'];C=tot['C']
    occlusion_ok=lambda a,b,eps:a is None and b is None or a is not None and b is not None and b>=a-eps
    support_roles=all(x['pairs']['B_smoothDepth']>=10 and x['pairs']['B_stepLine']>=10 for x in roles.values())
    enough=P['B_smoothDepth']>=50 and P['B_stepLine']>=100 and support_roles and sum(r['pairs']['B_smoothDepth']>0 for r in frames)>=3 and sum(r['pairs']['B_stepLine']>0 for r in frames)>=3
    step_guard=lambda p:p['B_stepLine']<20 or p['C_stepLine']>=.95*p['B_stepLine']
    protection_guard=lambda x:all(x['C'][k]<=x['B'][k]for k in ('actualFalseOpticalMouthZonePxFine','actualAugmentedInkOnAllProtectedOwnerPxFine'))
    gates={
      'G1_integrity_BParity_19':len(frames)==19 and all(r['baselineOriginalIntegerFieldsExact']==9 for r in frames),
      'G2_exterior_and_cross_owner':all(r['arms']['C']['exteriorRecall']>=.995 and r['crossOwnerDirectExact'] and occlusion_ok(r['arms']['B']['ownerTransitionRecall'],r['arms']['C']['ownerTransitionRecall'],.02)for r in frames) and occlusion_ok(B['ownerTransitionRecall'],C['ownerTransitionRecall'],.005),
      'G3_actual_plane_witness_support':bool(enough),
      'G4_plane_smooth_depth_removal':bool(P['B_smoothDepth']>0 and P['C_smoothDepth']<=.70*P['B_smoothDepth'] and P['B_smoothDepth']-P['C_smoothDepth']>=30 and all(v['pairs']['C_smoothDepth']<=v['pairs']['B_smoothDepth']for v in roles.values())),
      'G5_plane_step_noninferior':bool(P['B_stepLine']>0 and P['C_stepLine']>=.98*P['B_stepLine'] and all(step_guard(r['pairs'])for r in frames) and all(step_guard(v['pairs'])for v in roles.values())),
      'G6_normal_protection_subset':bool(all(r['normalBranchExact'] and r['candidateSubset']for r in frames)and protection_guard(tot) and all(protection_guard(x)for x in roles.values())),
      'G7_width_temporal':bool(all(abs(r['arms']['B']['actualOutsideWidthP10P50P90OutputPx'][1]-r['arms']['C']['actualOutsideWidthP10P50P90OutputPx'][1])<=.25 for r in frames) and len(temporal)==4 and sum(x['C']for x in temporal)<=sum(x['B']for x in temporal) and all(x['C']<=x['B']+4 for x in temporal)),
      'G8_native_RGBA_outside_unchanged':bool(all(r['arms'][a]['actualOriginalNativeRGBAOutsideInkExact']for r in frames for a in ('B','C'))),
    }
    res={'scope':'Original real 19 frozen native opaque held roster replay after original published B. B exact raw selective baseline, C single one-step same-owner slope residual (no changes to normal or cross-owner branch). Source normals and camera plane witnesses independent of slope estimator but not same-triangle/artist truth; old raw-dz labels circular compatibility proxy. No rendering or geometry changes, no new independent view data.','runUTC':utc(),'inputManifestSHA256':sha(I/'TRANSFER-MANIFEST.json'),'protocolSHA256':sha(ROOT/'protocol.md'),'codeSHA256':sha(Path(__file__)),'sourceQualificationSHA256':sha(ROOT/'source-qualification-slope.json'),'unitMechanismChecks':tests,'source_raw_hashes':21,'rows':frames,'aggregate':tot,'roles':roles,'temporalActual':temporal,'gates':gates,'passed':sum(gates.values()),'total':len(gates),'strictPass':all(gates.values()),'detectorTimesDescriptiveOnly':True,'elapsedBeforeFinalBoardS':time.perf_counter()-started,'maxRSSKiBBeforeFinalBoard':mem()}
    assert len(tiles)==4
    tiles.sort(key=lambda x:chosen.index(x[0]))
    bp=ROOT/'actual-outline-slope-board.jpg';assert not bp.exists();board(bp,tiles,tot,gates)
    res['compactBoardSHA256']=sha(bp);res['totalElapsedS']=time.perf_counter()-started;res['peakRSSKiB']=mem()
    save(ROOT/'result.json',res)
    print('FINAL',json.dumps({'gates':gates,'aggregate':tot,'temporal':temporal,'wallS':res['totalElapsedS'],'peakRSSKiB':res['peakRSSKiB'],'resultSHA256':sha(ROOT/'result.json')},allow_nan=False),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--phase',choices=['qualify','score'],required=True);args=ap.parse_args()
    run(args.phase)
