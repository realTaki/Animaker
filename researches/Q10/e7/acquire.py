"""Training source images only; held not acquired until candidate freeze."""
from pathlib import Path
import sys,json,time
import numpy as np
from PIL import Image
from scipy.ndimage import binary_erosion
import native as n
repo,wd,src=map(Path,sys.argv[1:]);n.setup(repo)
cfg=json.load(open(wd/'config.json'));assert n.sha(src)==cfg['sourceSHA'];assert not (wd/'selected.json').exists();T=time.monotonic()
for l in (wd/'acquisition-prereg.sha256').read_text().splitlines():
 h,p=l.split('  ',1);assert n.sha(wd/p)==h,p
g=n.scene(src,texture=True);assert g['textureSHA']==cfg['textureSHA']and g['nc']==76 and g['texture'].shape[:2]==(2048,2048)
mm=n.mips(g['texture']);train=[];vis=[];camlist=[]
for i,(yaw,pitch)in enumerate(cfg['train']):
 cam=n.camera(cfg,yaw,pitch);x=n.render_geo(g,cam);rgb=n.albedo(g,cam,x,mm);owner=x['owner'];good=owner>=0
 pp=wd/f'train-{i}.npz';np.savez_compressed(pp,rgb=rgb,owner=owner.astype('<i2'),near=x['near'].astype('<f4'))
 vis.append(np.bincount(owner[good],minlength=g['nc']));camlist.append(cam);train.append({'view':i,'yawPitch':[yaw,pitch],'sha':n.sha(pp),'actualHairPixels':int(good.sum())})
 print('TRAIN',i,int(good.sum()),flush=True)
V=np.array(vis);eligible=[];rects={}
for k in range(g['nc']):
 u=g['UV'][g['label']==k];p=g['hairF'][g['label'][g['hairF'][:,0]]==k]
 if len(np.unique(u,axis=0))<=1:continue
 x0,y0,x1,y1=n.rect(g,k,cfg['atlasSize']);A=(x1-x0)*(y1-y0)
 if not(0<A<=cfg['maxInteriorTexels']):continue
 if V[0,k]>=cfg['minTrainPixels'] and np.sum(V[1:,k]>=cfg['minTrainPixels'])>=cfg['minTrainOtherViews']:
  eligible.append(k);rects[k]=[x0,y0,x1,y1]
assert len(eligible)>=2,eligible
def selected_masks(k):
 masks=[];F=g['hairF'][g['label'][g['hairF'][:,0]]==k]
 for i in (0,1,5):
  cam=camlist[i];hit,_,_=n.raster(cam(g['hairP']),F,cam.size,not g['hairDouble']);masks.append(hit>=0)
 return masks
base=min(eligible,key=lambda k:(-V[0,k],k));chosen=[base];masks={k:selected_masks(k)for k in eligible};overlap=[]
while len(chosen)<3 and len(chosen)<len(eligible):
 options=[]
 for k in eligible:
  if k in chosen:continue
  by={a:int(sum((p&q).sum()for p,q in zip(masks[k],masks[a])))for a in chosen}
  score=sum(by.values());options.append((score,int(V[0,k]),-k,by))
 score,_,q,by=max(options,key=lambda v:v[:3])
 if score<=cfg['minOverlap']:break
 k=-q;chosen.append(k);overlap.append({'chart':k,'sumProjectedIsolateOverlapPixels':score,'withPrevious':{str(a):v for a,v in by.items()}})
assert len(chosen)>=2,(chosen,overlap)
# Actual known editable texel correspondence from selected original UV charts.
# Only physical mesh/UV/face normals, no source bitmap/hidden truth included in fitter packet.
S=cfg['atlasSize'];records=[];X=[];N=[];Y=[];owner=[];texel=[]
for k in chosen:
 rect=rects[k];x0,y0,x1,y1=rect;tid=np.flatnonzero(g['label'][g['hairF'][:,0]]==k);F=g['hairF'][tid];Vtx=g['UV']*S-[x0,y0]
 xyz=np.c_[Vtx,np.zeros(len(Vtx))];hit,bary,_=n.raster(xyz,F,(y1-y0,x1-x0),False);m=hit>=0;ys,xs=np.where(m)
 assert len(xs)>0 and len(xs)>=.95*(x1-x0)*(y1-y0),(k,len(xs),rect)
 rf=F[hit[m]];bb=bary[m];P=np.einsum('ij,ijk->ik',bb,g['hairP'][rf]);tri=g['hairP'][rf];normal=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);ll=np.linalg.norm(normal,axis=1)
 # Declared physical zero-area texels unavailable as direct observations;
 # keep target coordinates for same-chart fallback, normal=0 instead of inventing.
 valid=ll>1e-12;normal=n.unit(normal)
 X.append(P);N.append(normal);Y.append(valid);owner.append(np.full(len(P),k,int));texel.append(np.c_[xs+x0,ys+y0])
 records.append({'chart':k,'rect':rect,'paintedTexels':int(len(xs)),'rectTexels':int((x1-x0)*(y1-y0)),'physicalNormalQualifiedTexels':int(valid.sum()),'trainVisiblePixels':V[:,k].tolist(),'nativeChartTriangles':len(F)})
pack=wd/'sample-private.npz';np.savez_compressed(pack,P=np.vstack(X),N=np.vstack(N),normalOK=np.concatenate(Y),chart=np.concatenate(owner),xy=np.vstack(texel),hairDouble=bool(g['hairDouble']))
r={'scope':'Actual own native Pilot source fixed geometry, train observations only; texture used for intrinsic RGB capture but source bitmap not passed to fit. Same exact original atlas layout. No held acquisition.','sourceSHA':n.sha(src),'sourceFrame':'native posed rest world','sourceTexSHA':g['textureSHA'],'atlasSize':S,'hairDouble':g['hairDouble'],'eligible':eligible,'selected':chosen,'selectionOverlap':overlap,'charts':records,'trainingInputs':train,'sampleSHA':n.sha(pack),'priorMathSHA':n.sha(repo/'researches/Q9/e7/common.py'),'elapsedSeconds':time.monotonic()-T}
(wd/'selected.json').write_text(json.dumps(r,indent=2,sort_keys=True,allow_nan=False)+'\n');print(json.dumps(r,indent=2),flush=True)
