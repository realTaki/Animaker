"""Read-only actual held evaluator. Requires pre-frozen candidates and captured held truth."""
import argparse,hashlib,json,sys
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from PIL import Image,ImageDraw,ImageFont
from geometry import *
ROOT=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def gates(P,F,strict):
    t=P[F];d=np.linalg.norm(np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]),axis=1)
    oriented=np.concatenate([F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]]);E,inv,cnt=np.unique(np.sort(oriented,axis=1),axis=0,return_inverse=True,return_counts=True)
    sign=(oriented[:,0]<oriented[:,1])*2-1;sumori=np.bincount(inv,weights=sign)
    vol=np.sum(np.einsum('ij,ij->i',t[:,0],np.cross(t[:,1],t[:,2])))/6
    pairs=strict.exact(P.astype(float),F,np.ones(len(F),bool))
    # Connectivity by edge adjacency.
    adj=[set() for _ in P]
    for a,b in E:adj[a].add(int(b));adj[b].add(int(a))
    seen={0};todo=[0]
    for a in todo:
        for b in adj[a]-seen:seen.add(b);todo.append(b)
    return dict(V=len(P),T=len(F),Euler=int(len(P)-len(E)+len(F)),minDoubleAreaMm2=float(d.min()),signedVolumeMm3=float(vol),nonTwoIncidence=int((cnt!=2).sum()),windingBad=int((sumori!=0).sum()),connected=len(seen)==len(P),strictSelf=len(pairs),finite=bool(np.isfinite(P).all()),pass_=bool(np.isfinite(P).all() and d.min()>1e-8 and vol>0 and len(P)-len(E)+len(F)==2 and (cnt==2).all() and not np.any(sumori) and len(seen)==len(P) and len(pairs)==0))
def samples(P,F,count=10000,seed=741):
    rng=np.random.default_rng(seed);T=P[F];area=np.linalg.norm(np.cross(T[:,1]-T[:,0],T[:,2]-T[:,0]),axis=1);ids=rng.choice(len(F),count,p=area/area.sum());u=rng.random(count);v=rng.random(count);s=np.sqrt(u)
    return (1-s[:,None])*T[ids,0]+(s*(1-v))[:,None]*T[ids,1]+(s*v)[:,None]*T[ids,2]
def iou(a,b):
    inter=int((a&b).sum());un=int((a|b).sum());return inter/un if un else None
def mean(xs):return float(np.mean(xs))
def main():
    p=argparse.ArgumentParser();p.add_argument('--strict-gate',required=True,type=Path);a=p.parse_args();sys.path.insert(0,str(a.strict_gate.parent));import importlib.util
    spec=importlib.util.spec_from_file_location('strict',a.strict_gate);strict=importlib.util.module_from_spec(spec);spec.loader.exec_module(strict)
    assert sha(a.strict_gate)=='4204fede715e5206901397319e660751fbf72c2168a40cf807ad2c4418ff2a9c'
    freeze=json.load(open(ROOT/'freeze.json'));assert all(sha(ROOT/x['path'])==x['sha256'] for x in freeze['files'])
    d=ROOT/'held';src=np.load(d/'source-geometry-private.npz');P0,F0=src['P'],src['I'];CP,CF,CN=src['CP'],src['CI'],src['CN']
    hr=json.load(open(d/'receipt.json'));assert all(sha(d/k)==h for k,h in hr['files'].items())
    out=ROOT/'evaluation';out.mkdir(exist_ok=False);R={'freezeSHA256':sha(ROOT/'freeze.json'),'heldReceiptSHA256':sha(d/'receipt.json'),'source':dict(V=len(P0),T=len(F0)),'arms':{}}
    imgs={};ctxs={};s0=samples(P0,F0)
    for arm in 'ABC':
        a0=np.load(ROOT/'candidate'/f'{arm}-mesh.npz');P,F,q=a0['P'],a0['I'],a0['parameters'];g=gates(P,F,strict)
        # Complete connected closed target vs open cut: metric includes inferred rear/closure and is diagnostic.
        s=samples(P,F,seed=742);d1=cKDTree(s0).query(s)[0];d2=cKDTree(s).query(s0)[0]
        allP=np.concatenate([P,CP]);allF=np.concatenate([F,CF+len(P)])
        # Restrict context broad-phase to candidate subset to avoid unrelated source self pairs.
        chosen=np.arange(len(allF))<len(F);pp=strict.exact(allP,allF,chosen);pp=pp[(pp[:,0]<len(F))&(pp[:,1]>=len(F))]
        # Intersection locality: candidate and context triangle endpoints closest to prescribed cut plane.
        crossRoot=int(sum(np.min(np.abs(allP[allF[j]][:,0]-78))<=1e-7 for _,j in pp))
        rows=[]
        for row in hr['cameras']:
            y,e,slug=row['yaw'],row['elev'],row['slug'];Rcam=cam(y,e);t=np.load(d/f'{slug}-truth-private.npz');zt=t['depth'];nt=t['normal'];zc=t['contextDepth']
            z,ii,n=raster(P,F,Rcam);m0=np.isfinite(zt);m=np.isfinite(z);both=m0&m
            if not both.any():raise ValueError('no joint visible source pixels')
            depth=np.abs(z[both]-zt[both]);normal=np.rad2deg(np.arccos(np.clip(np.einsum('ij,ij->i',n[both],nt[both]),-1,1)))
            ct=m0&(zt>zc);cc=m&(z>zc);ci=iou(ct,cc)
            rows.append(dict(yaw=y,elev=e,IoU=iou(m0,m),sharedPixels=int(both.sum()),sourceMaskPixels=int(m0.sum()),candidateMaskPixels=int(m.sum()),depthMAEMm=mean(depth),normalMeanDeg=mean(normal),normalP95Deg=float(np.quantile(normal,.95)),contextEarIoU=ci,contextTruthPixels=int(ct.sum()),contextCandidatePixels=int(cc.sum())))
            imgs[arm,slug]=image(z,n,Rcam);base=np.asarray(Image.open(d/f'{slug}-context.png')).copy()
            # Rest of the source is deliberately not painted over the missing target in a candidate view.
            zctx,_,nc=raster(CP,CF,Rcam,CN);cb=image(zctx,nc,Rcam);cb[cc]=imgs[arm,slug][cc];ctxs[arm,slug]=cb
        R['arms'][arm]=dict(geometry=g,contextCrossTotal=len(pp),contextCrossTouchCutRoot=crossRoot,contextCrossOther=int(len(pp)-crossRoot),centroidSurfaceDistanceMm=float(np.linalg.norm(s.mean(0)-s0.mean(0))),geometryRMSMm=float(np.sqrt((np.mean(d1*d1)+np.mean(d2*d2))/2)),meanIoU=mean([x['IoU'] for x in rows]),minIoU=min(x['IoU'] for x in rows),meanDepthMAEMm=mean([x['depthMAEMm'] for x in rows]),meanNormalDeg=mean([x['normalMeanDeg'] for x in rows]),meanNormalP95Deg=mean([x['normalP95Deg'] for x in rows]),meanContextEarIoU=mean([x['contextEarIoU'] for x in rows if x['contextEarIoU'] is not None]),views=rows)
    A,B,C=[R['arms'][x] for x in 'ABC'];G=dict(allTopology=all(x['geometry']['pass_'] for x in [A,B,C]),B_IoU_gain=B['meanIoU']-A['meanIoU']>=.02,B_depth_gain=B['meanDepthMAEMm']<=.95*A['meanDepthMAEMm'],B_context_nonregress=B['meanContextEarIoU']>=A['meanContextEarIoU']-.01,C_normal_gain=C['meanNormalDeg']<=.9*B['meanNormalDeg'],C_IoU_nonregress=C['meanIoU']>=B['meanIoU']-.015,C_depth_nonregress=C['meanDepthMAEMm']<=B['meanDepthMAEMm']+.5)
    R['gates']=G;R['overallNumeric']=all(G.values());R['note']='Context exact strict crossing ignores tangency/coplanar/shared index; classification counts contact with cut-plane-edge context triangles, not anatomical acceptability. True source cut is open; candidate deliberately closed. Visual gate separate.'
    (out/'result.json').write_text(json.dumps(R,indent=2))
    # One actual clay comparison: fixed crops anchored to source/union, same scale for all candidate rows.
    cams=hr['cameras'];cols=5;w=230;h=194;left=185;offset=55;rows=8
    img=Image.new('RGB',(left+cols*w,offset+rows*h+35),(25,29,39));dr=ImageDraw.Draw(img);font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',15);bold=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',17)
    dr.text((12,12),'Q2/e11 | Actual source ear: 0/90 vs +45 contour vs local normal-relief',font=bold,fill='white')
    for l in range(2):
        for k,label in enumerate(['Actual cut source','A | 0° + 90°','B | +45° mask','C | B + normals']):
            dr.text((12,offset+(l*4+k)*h+80),label,font=font,fill='white')
    for j,row in enumerate(cams):
        r,c=divmod(j,cols);slug=row['slug'];gt=np.asarray(Image.open(d/f'{slug}-clay.png'));M=np.isfinite(np.load(d/f'{slug}-truth-private.npz')['depth']);allm=M.copy()
        for arm in 'ABC':allm|=np.any(imgs[arm,slug]!=np.array([38,43,54]),axis=-1)
        yy,xx=np.where(allm);cx=(xx.min()+xx.max())/2;cy=(yy.min()+yy.max())/2
        # fixed 126 px square, equivalent scale each patch; source and candidates same crop.
        box=(int(cx-68),int(cy-68),int(cx+68),int(cy+68))
        for k,a in enumerate(['truth','A','B','C']):
            p=gt if a=='truth' else imgs[a,slug];q=Image.fromarray(p).crop(box).resize((170,170),Image.Resampling.LANCZOS);x=left+c*w;y=offset+(r*4+k)*h
            img.paste(q,(x+20,y+20));dr.text((x+3,y+2),f'{row["yaw"]:+g}°/{row["elev"]:+g}°'+('' if a=='truth' else f' IoU {R["arms"][a]["views"][j]["IoU"]:.2f}'),font=font,fill='white')
    img.save(out/'actual-held-comparison.jpg',quality=92)
    # Context board has actual whole ear placement with fixed true scene and camera, not fabricated full candidate head.
    cen=Image.new('RGB',(4*270,4*285+45),(25,29,39));dd=ImageDraw.Draw(cen);dd.text((12,12),'Same actual head context | Source then A / B / C, fixed cameras',font=bold,fill='white')
    for j,which in enumerate([0,1,5,7]):
        row=cams[which];slug=row['slug'];srcim=np.asarray(Image.open(d/f'{slug}-context.png'));m=np.isfinite(np.load(d/f'{slug}-truth-private.npz')['depth']);yy,xx=np.where(m);cx=(xx.min()+xx.max())/2;cy=(yy.min()+yy.max())/2
        box=(int(cx-92),int(cy-110),int(cx+92),int(cy+110))
        for k,arm in enumerate(['source','A','B','C']):
            q=Image.fromarray(srcim if arm=='source' else ctxs[arm,slug]).crop(box).resize((223,250),Image.Resampling.LANCZOS);x=k*270;y=45+j*285;cen.paste(q,(x+20,y+22));dd.text((x+12,y+2),f'{arm}   {row["yaw"]:+g}°/{row["elev"]:+g}°',font=font,fill='white')
    cen.save(out/'actual-context-comparison.jpg',quality=92)
    print(json.dumps({a:{k:v for k,v in r.items() if k!='views'} for a,r in R['arms'].items()},indent=2));print(G)
if __name__=='__main__':main()
