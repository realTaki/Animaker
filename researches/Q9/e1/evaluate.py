"""Actual source contour, physical mesh, edit and runtime audit; no fitting."""
import argparse,hashlib,json,math,os,time
from pathlib import Path
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
from PIL import Image,ImageDraw,ImageFont
import sys
P=Path(__file__).resolve().parent
repo=Path(os.environ['ANIMAKER_REPO_ROOT'])
sys.path.insert(0,str(repo/'base/qa'))
import strict_crossing_gate as crossing
cfg=json.loads((P/'config.json').read_text())
TH=cfg['threshold'];sels={x['name']+' solid':x for x in cfg['selected']}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p):return json.loads(Path(p).read_text())
def save(p,obj):Path(p).write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
def blend(ctx,var):
    d={v['name']:v for v in var}
    return [d.get(x['name'],x) for x in ctx]
def arr(m):return np.asarray(m['vertices'],float),np.asarray(m['indices'],int).reshape(-1,3)
def proj(P,yaw,target,scale,anchor):
    a=np.radians(yaw);right=np.array([np.cos(a),0,-np.sin(a)]);up=np.array([0,1,0]);near=np.array([np.sin(a),0,np.cos(a)])
    q=P-np.array(target);return np.c_[q@right*scale+anchor[0],anchor[1]-q@up*scale,q@near],near,right
def raster(meshes,yaw,target,scale,anchor,WH,draw_rgb=False):
    W,H=WH;z=np.full((H,W),-np.inf,np.float32);owner=np.full((H,W),-1,np.int16);rgb=np.zeros((H,W,3),np.float32)+np.array([37,40,48])
    for gi,m in enumerate(meshes):
      v,f=arr(m);q,near,right=proj(v,yaw,target,scale,anchor);t=q[f];xlo=np.floor(t[:,:,0].min(1)).astype(int);xhi=np.ceil(t[:,:,0].max(1)).astype(int);ylo=np.floor(t[:,:,1].min(1)).astype(int);yhi=np.ceil(t[:,:,1].max(1)).astype(int)
      keep=np.flatnonzero((xhi>=0)&(xlo<W)&(yhi>=0)&(ylo<H))
      if draw_rgb:
        n=np.cross(v[f[:,1]]-v[f[:,0]],v[f[:,2]]-v[f[:,0]]);length=np.linalg.norm(n,axis=1);valid=length>1e-18;n[valid]/=length[valid,None]
        # Actual geometric vertex normals, area-weighted, double-sided ordinary clay.
        av=np.zeros_like(v);triN=np.cross(v[f[:,1]]-v[f[:,0]],v[f[:,2]]-v[f[:,0]])
        for j in range(3):np.add.at(av,f[:,j],triN)
        av/=np.maximum(1e-18,np.linalg.norm(av,axis=1,keepdims=True))
        light=np.array([-0.46,0.75,0.75]);light=light[0]*right+light[1]*np.array([0,1,0])+light[2]*near;light/=np.linalg.norm(light)
        C=m['color'];col=np.array([(C>>16)&255,(C>>8)&255,C&255],float)
        if m['name'] in sels:col=np.array([222.,184.,122.])
      for k in keep:
        a,b,c=t[k]
        x0=max(0,xlo[k]);x1=min(W-1,xhi[k]);y0=max(0,ylo[k]);y1=min(H-1,yhi[k])
        den=(b[1]-c[1])*(a[0]-c[0])+(c[0]-b[0])*(a[1]-c[1])
        if abs(den)<1e-10:continue
        X,Y=np.meshgrid(np.arange(x0,x1+1)+.5,np.arange(y0,y1+1)+.5)
        u=((b[1]-c[1])*(X-c[0])+(c[0]-b[0])*(Y-c[1]))/den;w=((c[1]-a[1])*(X-c[0])+(a[0]-c[0])*(Y-c[1]))/den;h=1-u-w
        dd=u*a[2]+w*b[2]+h*c[2];sub=z[y0:y1+1,x0:x1+1];ok=(u>=-1e-7)&(w>=-1e-7)&(h>=-1e-7)&(dd>sub)
        if not ok.any():continue
        sub[ok]=dd[ok];owner[y0:y1+1,x0:x1+1][ok]=gi
        if draw_rgb:
          vn=av[f[k]];shade=.43+.57*np.clip(vn@light,0,1);sh=u*shade[0]+w*shade[1]+h*shade[2];rgb[y0:y1+1,x0:x1+1][ok]=sh[ok,None]*col
    return owner,Image.fromarray(rgb.clip(0,255).astype(np.uint8)) if draw_rgb else None
OBS=load(repo/'scratch/willow/profile/hair-observed.json')
def contour_rows(ctx,anchor,roi_ref=None,save_masks=None):
    hair=[m for m in ctx if m['isHair']];allrows=[]
    for vv in OBS['views']:
      box=vv['crop'];cx,cy=box[:2];WH=(box[2]-cx,box[3]-cy)
      pts=np.array([p for line in vv['visibleOuter'] for p in line],float)
      own,_=raster(hair,vv['yaw'],anchor['crown'],anchor['pxPerMeter'],[vv['crown'][0]-cx,vv['crown'][1]-cy],WH)
      mask=ndimage.binary_fill_holes(own>=0);boundary=mask&~ndimage.binary_erosion(mask)
      Y,X=np.nonzero(boundary)
      if not len(X):raise RuntimeError('Empty true hair projection')
      xy=np.c_[X+.5+cx,Y+.5+cy];d,idx=cKDTree(xy).query(pts)
      k=own[Y[idx],X[idx]];names=[hair[i]['name'] if i>=0 else None for i in k]
      if roi_ref is None:roi=(d<=cfg['roi_baseline_distance_px']) & np.array([s in sels for s in names])
      else:
        orig=next(x for x in roi_ref if x['yaw']==vv['yaw'])
        assert orig['reference_points']==pts.tolist()
        roi=np.asarray(orig['roi'],bool)
      if save_masks:
        a=np.zeros((WH[1],WH[0],3),np.uint8);a[mask]=[218,195,150];a[boundary]=[232,111,87];canvas=Image.fromarray(a);dr=ImageDraw.Draw(canvas)
        for i,pt in enumerate(pts):dr.ellipse((pt[0]-cx-1.5,pt[1]-cy-1.5,pt[0]-cx+1.5,pt[1]-cy+1.5),fill=(29,227,193) if roi[i] else (124,167,231))
        canvas.save(save_masks/f'yaw{vv["yaw"]:+}.png')
      allrows.append({'yaw':vv['yaw'],'reference_points':pts.tolist(),'roi':roi.tolist(),'nearest_owner':names,'distances_px':d.tolist(),'mean_px':float(d.mean()),'roi_n':int(roi.sum()),'roi_mean_px':float(d[roi].mean()) if roi.any() else None})
    return allrows
def summarize_ref(rows):
    q=np.concatenate([x['distances_px'] for x in rows]);held=np.concatenate([x['distances_px'] for x in rows if x['yaw'] in cfg['held_source_cameras']]);roi=[d for x in rows for d,ok in zip(x['distances_px'],x['roi']) if ok]
    return {'all_n':len(q),'all_mean_px':float(q.mean()),'held_n':len(held),'held_mean_px':float(held.mean()),'roi_n':len(roi),'roi_views':sum(x['roi_n']>0 for x in rows),'roi_mean_px':float(np.mean(roi)) if len(roi)>=cfg['min_roi_points'] and sum(x['roi_n']>0 for x in rows)>=cfg['min_roi_views'] else None}
def geom_weld(v,f):
    _,ix,inv=np.unique(np.rint(v/TH['weld_quant_m']).astype(np.int64),axis=0,return_index=True,return_inverse=True)
    return v[ix],inv[f]
def edge_counts(f):
    e=np.sort(np.vstack([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]]),axis=1);_,n=np.unique(e,axis=0,return_counts=True)
    return {'boundary':int((n==1).sum()),'nonmanifold':int((n>2).sum())}
def cross_pairs(ma,mb):
    a,fa=arr(ma);b,fb=arr(mb);ta=a[fa];tb=b[fb];lo=np.maximum(ta.min((0,1)),tb.min((0,1)));hi=np.minimum(ta.max((0,1)),tb.max((0,1)))
    if np.any(lo>hi):return np.empty((0,2),int)
    ia=np.flatnonzero(((ta.max(1)>=lo)&(ta.min(1)<=hi)).all(1));ib=np.flatnonzero(((tb.max(1)>=lo)&(tb.min(1)<=hi)).all(1))
    if not len(ia) or not len(ib):return np.empty((0,2),int)
    p=crossing.cross_exact(a,fa[ia],b,fb[ib]);return np.c_[ia[p[:,0]],ib[p[:,1]]]
def nearest_surface(p,tri):
    # Exact closest distance to all triangle surfaces: plane projection inside, all three edge segments otherwise.
    a=tri[:,0];b=tri[:,1];c=tri[:,2];u=b-a;v=c-a;w=p-a
    uu=(u*u).sum(1);uv=(u*v).sum(1);vv=(v*v).sum(1);uw=(u*w).sum(1);vw=(v*w).sum(1);den=uu*vv-uv*uv
    s=np.divide(vv*uw-uv*vw,den,out=np.zeros_like(den),where=den>1e-32);t=np.divide(uu*vw-uv*uw,den,out=np.zeros_like(den),where=den>1e-32)
    inside=(s>=0)&(t>=0)&(s+t<=1)&(den>1e-32);dist=np.full(len(tri),np.inf);dist[inside]=np.linalg.norm(w[inside]-s[inside,None]*u[inside]-t[inside,None]*v[inside],axis=1)
    for a,b in [(a,b),(b,c),(c,a)]:
      u=b-a;x=p-a;t=np.clip(np.divide((u*x).sum(1),(u*u).sum(1),out=np.zeros(len(u)),where=(u*u).sum(1)>1e-32),0,1)
      dist=np.minimum(dist,np.linalg.norm(x-t[:,None]*u,axis=1))
    return float(dist.min())
def smoothness(r):
    r=np.asarray(r);t=np.diff(r,axis=0);norm=np.linalg.norm(t,axis=2);valid=(norm[1:]>1e-12)&(norm[:-1]>1e-12);dot=(t[1:]*t[:-1]).sum(2)/np.maximum(norm[1:]*norm[:-1],1e-30)
    a=np.degrees(np.arccos(np.clip(dot[valid],-1,1)));return float(np.percentile(a,95)) if len(a) else None
def norm_stats(x):
    x=np.asarray(x,float);return {'rms':float(np.sqrt(np.mean(x*x))),'p95':float(np.percentile(x,95)),'max':float(x.max())}
def per_mesh(m,A,others,ink=None):
    v,f=arr(m);wv,wf=geom_weld(v,f);t=v[f];area=np.linalg.norm(np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]),axis=1)/2
    root=sels[m['name']]['root_u'];st=np.asarray(m['station']);rf=st[f].mean(1);native_uv=np.asarray(m['uv']).reshape(-1,2)
    assert len(st)==len(v)
    selfpairs=crossing.exact(wv,wf,np.ones(len(wf),bool))
    ctx={};root_count=outside=0;head_out=hair_out=0
    for o in others:
      if o['name']==m['name']:continue
      a=cross_pairs(m,o);n=len(a)
      if not n:continue
      r=int((rf[a[:,0]]<root).sum());out=n-r;ctx[o['name']]={'raw':n,'root':r,'outside_root':out};root_count+=r;outside+=out
      if o['isHair']:hair_out+=out
      else:head_out+=out
    r=np.asarray(m['orderedRings']);ar=np.asarray(A['orderedRings']);dif=np.linalg.norm(r-ar,axis=2)
    out={'V':len(v),'T':len(f),'weldedV':len(wv),'raw_edges':edge_counts(f),'welded_edges':edge_counts(wf),'degenerate_T':int((area<TH['min_area_m2']).sum()),'self_strict_pairs':len(selfpairs),'cross_root':root_count,'cross_outside':outside,'cross_outside_head':head_out,'cross_outside_hair':hair_out,'cross_by_context':ctx,'root_ring_max_vs_baseline_m':float(dif[0].max()),'tip_ring_max_vs_baseline_m':float(dif[-1].max()),'ring_error_vs_baseline_m':norm_stats(dif.ravel()),'longitudinal_angle_p95_deg':smoothness(r),'old_uv_V_station_max_error':float(np.abs(native_uv[:,1]-st).max()),'old_uv_V_station_exact_fraction':float(np.mean(np.abs(native_uv[:,1]-st)<1e-5)),'raw_author_rows':m['rawAuthorRows'],'fitted_rows':m['fittedRows'],'derived_nurbs_controls':m['derivedNurbsControls']}
    if ink:
      pts=np.concatenate([np.asarray(q['vertices']) for q in ink]);ds=np.array([nearest_surface(p,t) for p in pts]);out['original_ink_point_surface_distance_m']=norm_stats(ds)
    return out
def edit_metrics(rest,edited):
    r=np.asarray(rest['orderedRings']);e=np.asarray(edited['orderedRings']);v=e-r;dr=np.asarray(edited['rawTip'])-rest['rawTip'];req=sels[rest['name']]['edit_dx_m'];n=int(cfg['samples']*.2)+1
    return {'root_max_m':float(np.linalg.norm(v[0],axis=1).max()),'tip_raw_dx_m':float(dr[0]),'tip_raw_requested_dx_m':req,'tip_raw_abs_error_m':float(abs(dr[0]-req)),'tip_physical_dx_m':float(v[-1,:,0].mean()),'proximal_rms_m':float(np.sqrt(np.mean(np.linalg.norm(v[:n],axis=2)**2))),'changed_rows_over_0p1mm':int((np.linalg.norm(v,axis=2).max(1)>.0001).sum())}
def display_meshes(ctx,arm,mode,outdir):
    d=outdir/f'{arm}-{mode}';d.mkdir(exist_ok=True,parents=True)
    v=np.concatenate([np.array(m['vertices'])for m in ctx]);lo=v.min(0);hi=v.max(0)
    # Frozen display framing derived only once from baseline anchor and fixed design extent.
    scale=520*.85/.84;target=[0,1.42,-.05];wh=(430,520);yx=[wh[0]/2,wh[1]/2]
    for y in cfg['display_cameras']:
      _,im=raster(ctx,y,target,scale,yx,wh,True);im.save(d/f'{y:+}.png')
    # Lock-specific actual isolated geometry views, same unaltered context as masks elsewhere.
    for m in ctx:
      if m['name'] not in sels:continue
      sub=d/m['name'].replace(' ','-');sub.mkdir(exist_ok=True)
      # Fix local range from baseline raw case length only, independent of alternative.
      orig=next(q for q in load(P/'out/baseline.json')['results']['A']['rest']if q['name']==m['name'])
      x=np.array(orig['vertices']);cent=(x.min(0)+x.max(0))/2;span=max((x.max(0)-x.min(0)).max(),.01)*1.2
      for y in [0,-90,180]:
        _,im=raster([m],y,cent,260*.88/span,[130,160],(260,320),True);im.save(sub/f'{y:+}.png')
def gates(R,ref,ed,base,available,timing):
    out={}
    for a in available:
      if a=='A':continue
      ref_ok=all(ref[a][ph]['all_mean_px']<=ref['A'][ph]['all_mean_px']+TH['whole_error_px'] and ref[a][ph]['held_mean_px']<=ref['A'][ph]['held_mean_px']+TH['whole_error_px'] for ph in ['rest','edit'])
      roi_status='not_identifiable' if ref['A']['rest']['roi_mean_px'] is None else all(ref[a][ph]['roi_mean_px']<=ref['A'][ph]['roi_mean_px']+TH['roi_error_px'] for ph in ['rest','edit'])
      flat=[(ph,name,R[a][ph][name],R['A'][ph][name])for ph in ['rest','edit']for name in sels]
      seam=all(q['welded_edges']['boundary']<=p['welded_edges']['boundary'] and q['welded_edges']['nonmanifold']<=p['welded_edges']['nonmanifold'] and q['degenerate_T']<=p['degenerate_T'] for _,_,q,p in flat)
      collision=all(q['self_strict_pairs']<=p['self_strict_pairs'] and q['cross_outside_head']<=p['cross_outside_head'] and q['cross_outside_hair']<=p['cross_outside_hair'] for _,_,q,p in flat)
      root=all(q['root_ring_max_vs_baseline_m']<=TH['root_m'] for _,_,q,p in flat) and all(ed[a][n]['root_max_m']<=TH['root_m']+ed['A'][n]['root_max_m'] for n in sels)
      edit_ok=all(ed[a][n]['tip_raw_abs_error_m']<=ed['A'][n]['tip_raw_abs_error_m']+TH['tip_extra_error_m'] and ed[a][n]['proximal_rms_m']<=ed['A'][n]['proximal_rms_m']+TH['proximal_extra_rms_m'] for n in sels)
      control=all(q['raw_author_rows']==p['raw_author_rows'] for _,_,q,p in flat)
      old_uv=all(q['old_uv_V_station_max_error']<1e-5 for _,_,q,p in flat)
      def rel(old,new):return (old-new)/old if old>1e-12 else None
      ang=rel(np.mean([p['longitudinal_angle_p95_deg']for _,_,q,p in flat]),np.mean([q['longitudinal_angle_p95_deg']for _,_,q,p in flat]))
      cr=rel(sum(p['self_strict_pairs']+p['cross_outside']for _,_,q,p in flat),sum(q['self_strict_pairs']+q['cross_outside']for _,_,q,p in flat))
      sp=rel(np.mean([ed['A'][n]['proximal_rms_m']for n in sels]),np.mean([ed[a][n]['proximal_rms_m']for n in sels]))
      quality=any(x is not None and x>=TH['required_quality_relative_gain'] for x in [ang,cr,sp])
      # No measured human tool labor or full production ink+rig adapter implemented; cannot grant integration win.
      integration=False
      ratio=np.median([v[a]['total_median_ms']/v['A']['total_median_ms'] for v in timing.values()])
      flags={'whole_and_held_contour_noninferior':ref_ok,'local_roi_noninferior':roi_status,'welded_topology_noninferior':seam,'strict_crossing_noninferior':collision,'root_contract':root,'edit_error_and_proximal_noninferior':edit_ok,'independent_control_count':control,'quality_or_proven_integration_gain':quality or integration,'total_timing_bound':bool(ratio<=TH['max_rebuild_ratio'])}
      # Unknown actual local source visibility cannot support an unconditional positive.
      out[a]={'gates':flags,'relative_gain':{'smoothness':ang,'strict_crossing':cr,'proximal':sp},'native_old_UV_compatible':old_uv,'actual_integration_gain_demonstrated':integration,'median_total_rebuild_ratio':float(ratio),'recommend':'scoped_candidate' if all(x is True for x in flags.values()) else 'not_promoted'}
    return out
def main():
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['roi','compare']);ap.add_argument('--no-images',action='store_true');a=ap.parse_args()
    assert sha(repo/'scratch/willow/profile/hair-observed.json')==load(P/'source-checks.json')['scratch/willow/profile/hair-observed.json']
    assert sha(repo/'scratch/willow/inputs/views/body/full-body-four-view.png')==OBS['sourceSHA256']
    t=time.perf_counter();base=load(P/'out/baseline.json')
    if a.stage=='roi':
      d=P/'out/roi-stage';d.mkdir(exist_ok=True)
      rows=contour_rows(blend(base['context'],base['results']['A']['rest']),base['anchor'],save_masks=d)
      output={'baseline_file_sha256':sha(P/'out/baseline.json'),'reference_annotation_sha256':sha(repo/'scratch/willow/profile/hair-observed.json'),'anchor':base['anchor'],'rows':rows,'summary':summarize_ref(rows)}
      save(P/'out/roi-frozen.json',output);print('baseline-only ROI',sha(P/'out/roi-frozen.json'),output['summary']);return
    roi=load(P/'out/roi-frozen.json');assert roi['baseline_file_sha256']==sha(P/'out/baseline.json')
    D=load(P/'out/comparison.json');assert D['results']['A']==base['results']['A'];available=list(D['results'])
    R={};ref={};full_ref={};ed={};timing={};outdir=P/'out/actual-renders';outdir.mkdir(exist_ok=True);overlaydir=P/'out/overlays';overlaydir.mkdir(exist_ok=True)
    for arm in available:
      R[arm]={};ref[arm]={};full_ref[arm]={};ed[arm]={}
      for ph in ['rest','edit']:
        ctx=blend(D['context'],D['results'][arm][ph]);od=overlaydir/f'{arm}-{ph}';od.mkdir(exist_ok=True)
        rows=contour_rows(ctx,D['anchor'],roi['rows'],save_masks=od);ref[arm][ph]=summarize_ref(rows);full_ref[arm][ph]=rows
        R[arm][ph]={}
        for m in D['results'][arm][ph]:
          A=next(o for o in D['results']['A'][ph] if o['name']==m['name'])
          R[arm][ph][m['name']]=per_mesh(m,A,ctx,D['ink'][m['name'][:-6]] if ph=='rest' else None)
        print(arm,ph,ref[arm][ph],flush=True)
        if not a.no_images:display_meshes(ctx,arm,ph,outdir)
      for n in sels:
        ed[arm][n]=edit_metrics(next(m for m in D['results'][arm]['rest']if m['name']==n),next(m for m in D['results'][arm]['edit']if m['name']==n))
    for case,cs in D['timings'].items():
      timing[case]={arm:{'total_median_ms':float(np.median(x['totalMs'])),'total_p95_ms':float(np.percentile(x['totalMs'],95)),'operator_median_ms':float(np.median(x['operatorMs'])),'operator_p95_ms':float(np.percentile(x['operatorMs'],95)),'n':len(x['totalMs'])}for arm,x in cs.items()}
    o={'baseline_sha256':sha(P/'out/baseline.json'),'comparison_sha256':sha(P/'out/comparison.json'),'roi_sha256':sha(P/'out/roi-frozen.json'),'baseline_canonical_match':D['canonical_match'],'actual_GLTFLoader_roundtrip':D['roundtrip'],'meshes':R,'source_contour':ref,'all_source_point_distances':full_ref,'edit':ed,'timing':timing,'gates':gates(R,ref,ed,base,available,timing),'elapsed_seconds':time.perf_counter()-t,'scope':'Actual existing user role Willow models; no pose/animation proof; approximate generated 2D contour, not truth of 3D shape.'}
    save(P/'out/result.json',o);print('RESULT',sha(P/'out/result.json'),json.dumps(o['gates']),flush=True)
if __name__=='__main__':main()
