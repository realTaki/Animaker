"""One authorized private mature anime model exercise. No game asset release.
Ground truth is only the rendered actual source visible surface, not volume.
"""
from pathlib import Path
import os
import sys,json,hashlib,time
import numpy as np
from PIL import Image
sys.path.insert(0,str(Path(__file__).parent.parent))
from vh_core import *
R=Path(os.environ['ANIMAKER_Q2_TRUTH']);D=Path(__file__).parent
receipt=json.loads((R/'camera-and-source-receipt.json').read_text())
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
raw=np.load(R/receipt['private_source_geometry']['file']);assert sha(R/receipt['private_source_geometry']['file'])==receipt['private_source_geometry']['sha256']
scale=float(raw['scale']);target=raw['target']
p=(raw['P']-target)*scale;P=np.c_[p[:,0],-p[:,2],-p[:,1]];I=raw['I'][:,[0,2,1]]
Part=raw['triangle_part'];partnames={i+1:k for i,k in enumerate(raw['part_name'])}
# fixed common grid, exact source geometry in observed camera framing.
grid=Grid((np.arange(-245,245+2.5,5,dtype=np.float32),np.arange(-295,295+2.5,5,dtype=np.float32),np.arange(-245,245+2.5,5,dtype=np.float32)))
def load(row):
    for v in row['files'].values():assert sha(R/v['path'])==v['sha256']
    m=np.asarray(Image.open(R/row['files']['mask']['path']).convert('L'))>127
    x=np.load(R/row['files']['visible']['path'])
    depth=np.asarray(x['depth'],float)*scale;part=x['semantic_part'];assert np.array_equal(m,np.isfinite(depth))and np.array_equal(m,x['triangle_id']>=0)
    return dict(yaw=row['yaw_deg'],pitch=row['elevation_deg'],m=m,depth=depth,part=part)
def basis(yaw,elev):
    a,b=np.deg2rad([yaw,elev]);toward=np.array([np.sin(a)*np.cos(b),-np.sin(b),np.cos(a)*np.cos(b)])
    mat=ortho_yaw_elev(yaw,elev);return mat,toward
def zrender(p,t,yaw,elev,W=640):
    mat,d=basis(yaw,elev);Q=project(p,mat);Z=p@d;zbuf=np.full((W,W),-np.inf,float)
    N=np.cross(p[t[:,1]]-p[t[:,0]],p[t[:,2]]-p[t[:,0]])
    for ids in t[(N@d)>0]:
        q=Q[ids];x0=max(0,int(np.floor(q[:,0].min())));x1=min(W-1,int(np.ceil(q[:,0].max())));y0=max(0,int(np.floor(q[:,1].min())));y1=min(W-1,int(np.ceil(q[:,1].max())))
        if x1<x0 or y1<y0:continue
        a,b,c=q;den=(b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])
        if abs(den)<1e-9:continue
        X,Y=np.meshgrid(np.arange(x0,x1+1)+.5,np.arange(y0,y1+1)+.5)
        u=((X-a[0])*(c[1]-a[1])-(Y-a[1])*(c[0]-a[0]))/den
        v=((b[0]-a[0])*(Y-a[1])-(b[1]-a[1])*(X-a[0]))/den
        z=Z[ids[0]]+u*(Z[ids[1]]-Z[ids[0]])+v*(Z[ids[2]]-Z[ids[0]])
        b0=zbuf[y0:y1+1,x0:x1+1];k=(u>=-1e-6)&(v>=-1e-6)&(u+v<=1+1e-6)&(z>b0);b0[k]=z[k]
    zbuf[~np.isfinite(zbuf)]=np.nan
    return zbuf
def depth_eval(p,t,refs):
    near=vtkImplicitPolyDataDistance();near.SetInput(polydata(p,t))
    parts={};views=[];gparts={};samples={}
    for k,r in enumerate(refs):
        z=zrender(p,t,r['yaw'],r['pitch']);mask=np.isfinite(z);a=r['m'];valid=a&mask
        info={'yaw':r['yaw'],'elevation':r['pitch'],'maskIoU':float(np.sum(a&mask)/np.sum(a|mask)),'coverage':float(valid.sum()/max(1,a.sum())),'depthMAEmm':float(np.mean(abs(z[valid]-r['depth'][valid]))/scale*1000)if valid.any()else None,'biasMm':float(np.mean(z[valid]-r['depth'][valid])/scale*1000)if valid.any()else None}
        views.append(info);mat,d=basis(r['yaw'],r['pitch']);rg=np.random.default_rng(679+k)
        for partid in partnames:
            g=(r['part']==partid)&a;v=g&mask
            if not g.any():continue
            entry=parts.setdefault(partid,[0,0,[]]);entry[0]+=int(g.sum());entry[1]+=int(v.sum());entry[2].append((z[v]-r['depth'][v])/scale*1000)
            # uniform source visible pixels for that actual part. Backproject
            # these actual observed GT surface points; candidate has no labels.
            ix=np.flatnonzero(g);ix=rg.choice(ix,min(len(ix),96),replace=False);yy,xx=np.unravel_index(ix,g.shape)
            q=(xx+.5-320)[:,None]*mat[0,:3]+(yy+.5-320)[:,None]*mat[1,:3]+r['depth'][yy,xx,None]*d
            dd=np.array([abs(near.EvaluateFunction(a0))/scale*1000 for a0 in q]);samples.setdefault(partid,[]).append(dd)
    res={}
    for i,(n,nv,err) in parts.items():
        e=np.concatenate(err);d=np.concatenate(samples[i])
        res[partnames[i]]={'actualVisiblePixels':n,'bothVisiblePixels':nv,'coverage':nv/n,'sameRayDepthMAEMm':float(np.mean(abs(e)))if len(e)else None,'sameRayDepthP95Mm':float(np.quantile(abs(e),.95))if len(e)else None,'sameRaySignedBiasMm':float(e.mean())if len(e)else None,'visibleGT_to_candidateNearestMm':{'samples':len(d),'mean':float(d.mean()),'p50':float(np.quantile(d,.5)),'p95':float(np.quantile(d,.95))}}
    return {'views':views,'summary':{k:float(np.mean([v[k]for v in views if v[k]is not None]))for k in ['maskIoU','coverage','depthMAEmm','biasMm']},'byActualGTPart':res}
# Validate raster and camera convention on actual source itself, including
# one horizontal and one actual mixed-elevation true view; no volume target.
for g in ['fit_horizontal','fit_mixed']:
    rr=load(receipt['groups'][g]['head_hair'][0]);z=zrender(P,I,rr['yaw'],rr['pitch']);a=rr['m'];b=np.isfinite(z);v=a&b
    print('own actual source depth validation',g,'IoU',np.sum(a&b)/np.sum(a|b),'depth mm',np.mean(abs(z[v]-rr['depth'][v]))/scale*1000,flush=True)
# Same six views, same independent held, same complexity for method comparison,
# no closed GT volume for open/source mixed semantic head.
protos={}
for variant in ('head_hair','face_bare'):
    refs=[load(x)for group in ('held_yaw','held_elevation')for x in receipt['groups'][group][variant]]
    for regime in ('fit_horizontal','fit_mixed'):
        if variant=='face_bare' and regime=='fit_mixed':continue
        name=variant+'-'+regime
        a=[load(x)for x in receipt['groups'][regime][variant]];t0=time.perf_counter()
        support=[projected_support(grid,q['m'],ortho_yaw_elev(q['yaw'],q['pitch']),complete_in_frame=True)for q in a];f=integrate_supports(support,0)
        result={'fitMaskAreas':[int(q['m'].sum())for q in a],'hypothesisOnlyClosedVolume':True,'gridPositiveVoxelCount_NotGTVolume':int((f>=0).sum()),'scope':'For face_bare this is the deliberate naive-closed-shell counterexample, not reconstructing missing rear geometry. For head_hair this still gives a visual outer support only. No source GPT volume IoU.'}
        try:
            p,t=extract(f,grid);result['raw']=topology(p,t);p,t=simplify(p,t,6000);p,t,h=glb_roundtrip(D/(name+'.glb'),p,t,scale);result['actual']=topology(p,t);result['sha']=h
            result['heldVisible']=depth_eval(p,t,refs)
        except ValueError as exc:result['rejected']=str(exc)
        result['runtimeSec']=time.perf_counter()-t0;protos[name]=result
        print(name,{k:v for k,v in result.items()if k not in ['heldVisible']},flush=True)
        if 'heldVisible'in result:print('held summary',result['heldVisible']['summary'],'parts',{k:(round(v['coverage'],3),round(v['sameRayDepthMAEMm'],2)if v['sameRayDepthMAEMm']is not None else None,round(v['visibleGT_to_candidateNearestMm']['p95'],2))for k,v in result['heldVisible']['byActualGTPart'].items()},flush=True)
        (D/'private-visible-hull-results.json').write_text(json.dumps(dict(scope='Private technical analysis only. Underlying game asset not licensed as open source. No publishing/training. Report visible actual surfaces, not missing hidden skull as a defect; input depth NOT used to generate hull. Synthetic source frames fixed and same 11 independent held',sourceSHA=receipt['source_sha256'],cameraReceiptSHA=sha(R/'camera-and-source-receipt.json'),results=protos),indent=2))
