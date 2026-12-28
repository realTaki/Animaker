"""Q2/e12 fit: only sanitized source masks/labels, prior generated normals and new inferred depth PNG."""
import argparse,hashlib,json,math,sys,time
from pathlib import Path
import numpy as np
from scipy import ndimage,sparse
from scipy.sparse.linalg import spsolve
from PIL import Image
ROOT=Path(__file__).resolve().parent
P=json.load(open(ROOT/'protocol.json'));ARMS=['A0-hull-front','A1-hull-middle','N-normal-only','D-depth-only','C-normal-depth']
def sha(x):return hashlib.sha256(Path(x).read_bytes()).hexdigest()
def align_depth(path,mask):
 im=Image.open(path);sz=im.size;fmt=im.format;mode=im.mode
 if fmt!='PNG' or min(sz)/max(sz)<.99:return None,dict(eligible=False,reason='not square PNG',size=sz,format=fmt,mode=mode)
 W=mask.shape[0];rgb=np.asarray(im.convert('RGB').resize((W,W),Image.Resampling.BILINEAR),float);gray=rgb.mean(-1);pred=gray>12;chroma=rgb.max(-1)-rgb.min(-1);center=(W-1)/2
 best=None
 for k,sca in enumerate(np.linspace(.90,1.10,11)):
  s=ndimage.affine_transform(pred.astype(np.uint8),np.eye(2)/sca,offset=np.full(2,center*(1-1/sca)),order=0,mode='constant',cval=0,prefilter=False)>0
  for dy in range(-16,17):
   y0=max(0,dy);y1=min(W,W+dy)
   for dx in range(-16,17):
    x0=max(0,dx);x1=min(W,W+dx)
    a=s[y0-dy:y1-dy,x0-dx:x1-dx];b=mask[y0:y1,x0:x1];inter=np.count_nonzero(a&b);union=np.count_nonzero(a)+np.count_nonzero(mask)-inter
    score=inter/union if union else 0;key=(-score,abs(math.log(sca)),dy*dy+dx*dx,k,dy,dx)
    if best is None or key<best[0]:best=(key,float(sca),dy,dx)
 key,s,dy,dx=best;offset=np.full(2,center)-(np.full(2,center)+[dy,dx])/s;M=np.eye(2)/s
 w=ndimage.affine_transform(pred.astype(float),M,offset=offset,order=1,prefilter=False)
 seg=ndimage.affine_transform(pred.astype(np.uint8),M,offset=offset,order=0,prefilter=False)>0
 g=ndimage.affine_transform(gray*pred,M,offset=offset,order=1,prefilter=False)/np.maximum(w,1e-12)
 c=ndimage.affine_transform(chroma*pred,M,offset=offset,order=1,prefilter=False)/np.maximum(w,1e-12)
 valid=seg&mask&(w>1e-12)&(c<=18)
 iou=float((seg&mask).sum()/(seg|mask).sum());v=float(valid.sum()/mask.sum())
 score=dict(eligible=iou>=.90 and v>=.90,rawSize=list(sz),mode=mode,format=fmt,sha256=sha(path),registration=dict(scale=s,dy=int(dy),dx=int(dx)),maskIoU=iou,valid_fraction=v,source_mask_pixels=int(mask.sum()),generated_mask_pixels=int(pred.sum()),registered_mask_pixels=int(seg.sum()),registered_valid_pixels=int(valid.sum()),rawForegroundGrayRange=[float(gray[pred].min()),float(gray[pred].max())] if pred.any() else None,rawForegroundChromaP95=float(np.quantile(chroma[pred],.95)) if pred.any() else None)
 return (g,valid,seg),score
def gauge(gray,lo,hi,width,sign=1):
 p10,p90=np.quantile(gray,[.1,.9]);rng=p90-p10
 if rng<=1e-8:raise ValueError('degenerate generated depth intensity quantile')
 q=sign*(gray-p10)/rng
 scales=np.unique(np.r_[np.linspace(.1*width,1.2*width,81),.5*width]);records=[];best=None
 for a in scales:
  x=q*a;low=float(np.quantile(lo-x,.95));high=float(np.quantile(hi-x,.05));b=high if low<=high else .5*(low+high)
  z=x+b;v=np.maximum(lo-z,0)+np.maximum(z-hi,0);g=float(v.mean()+.04*np.abs(z-hi).mean()+.025*abs(a-.5*width))
  key=(g,abs(a-.5*width),float(a));records.append((a,b,g,float(v.mean()),float((v>1e-6).mean()),low<=high))
  if best is None or key<best[0]:best=(key,z,float(a),b,v)
 key,z,a,b,v=best;rec=dict(sign=sign,p10=float(p10),p90=float(p90),scalePxPerP10P90=a,offsetPx=b,objectivePx=key[0],intervalViolationMeanPx=float(v.mean()),intervalViolationRate=float((v>1e-6).mean()),nearOptimalScaleCount=int(sum(r[2]<=key[0]+.5 for r in records)),scaleGridCount=len(records),nearOptimalScaleRangePx=[float(min(r[0] for r in records if r[2]<=key[0]+.5)),float(max(r[0] for r in records if r[2]<=key[0]+.5))],objectiveRange=[float(min(r[2] for r in records)),float(max(r[2] for r in records))],widthObservedPx=int(width),records=[[float(x) if not isinstance(x,(bool,np.bool_)) else bool(x) for x in y] for y in records])
 return z,rec
def joint(N,labels,Y,X,d,shape):
 W=shape[0];index=np.full(shape,-1,int);index[Y,X]=np.arange(len(Y));n=N[Y,X].astype(float);nz=n[:,2];s=[-n[:,0]/np.maximum(nz,.12),n[:,1]/np.maximum(nz,.12)];i0=[];j0=[];w0=[];g0=[]
 for (dy,dx),p in zip([(0,1),(1,0)],s):
  ii=np.flatnonzero((Y+dy<W)&(X+dx<W));jj=index[Y[ii]+dy,X[ii]+dx];k=jj>=0;ii=ii[k];jj=jj[k]
  keep=(nz[ii]>.12)&(nz[jj]>.12)&(labels[Y[ii],X[ii]]==labels[Y[jj],X[jj]])&(np.einsum('ij,ij->i',n[ii],n[jj])>=np.cos(np.radians(50)))
  i,j=ii[keep],jj[keep];i0.append(i);j0.append(j);w0.append(np.minimum(nz[i],nz[j])**2);g0.append(.5*(p[i]+p[j]))
 i=np.concatenate(i0);j=np.concatenate(j0);w=np.concatenate(w0);g=np.concatenate(g0);I=np.arange(len(Y));lam=.08
 L=sparse.coo_matrix((np.r_[w,w,-w,-w,np.full(len(I),lam)],(np.r_[i,j,i,j,I],np.r_[i,j,j,i,I])),shape=(len(I),len(I))).tocsc()
 b=lam*d.copy();np.add.at(b,i,-w*g);np.add.at(b,j,w*g);out=spsolve(L,b);assert np.isfinite(out).all()
 res=out[j]-out[i]-g;return out,dict(normalEdges=len(i),lambdaDepth=lam,normalEdgeRMS=float(np.sqrt(np.sum(w*res**2)/w.sum())),depthAnchorRMS=float(np.sqrt(np.mean((out-d)**2))))
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--e9-code',type=Path,required=True);ap.add_argument('--depth-front',type=Path,required=True);ap.add_argument('--depth-oblique',type=Path,required=True);a=ap.parse_args()
 sys.path.insert(0,str(a.e9_code));import fit as e9
 assert sha(a.e9_code/'fit.py')=='5a5b2e85acab46d99166659f67fcc51683c0aeaf63eb446e873c6b61568cfdb6'
 d=ROOT/'observations';rr=json.load(open(d/'receipt.json'));obs=[]
 for row in rr['train']:
  x=d/row['name'];assert sha(x)==row['sha256']
  q=np.load(x);assert set(q.files)=={'mask','labels'};obs.append((row['camera'],dict(q)))
 norms=[]
 for row in rr['normal']:
  x=d/row['path'];assert sha(x)==row['sha256'];q=np.load(x);assert set(q.files)=={'normal','valid','mask'};norms.append(dict(q))
 paths=[a.depth_front,a.depth_oblique];out=ROOT/'candidate';out.mkdir(exist_ok=False);allfiles=[];rows=[];eligible=True
 for k in range(2):
  t=time.perf_counter();cam,v=obs[k];m=v['mask'];D,dg=align_depth(paths[k],m);row=dict(camera=cam,generatedDepthInput=dg)
  if D is None or not dg['eligible']:
   eligible=False;rows.append(row);continue
  gray,dvalid,maskgen=D;N=norms[k]['normal'];nvalid=norms[k]['valid'];Y0,X0,lo0,hi0,tot=e9.intervals(obs,k)
  use=dvalid[Y0,X0]&nvalid[Y0,X0];Y,X,lo,hi=Y0[use],X0[use],lo0[use],hi0[use];frac=float(use.mean())
  row.update(hullPixels=len(Y0),commonPixels=len(Y),commonHullFraction=frac,sourcePixels=int(m.sum()))
  zpath=out/f'registered-depth-{k:02d}.npz';np.savez_compressed(zpath,gray=gray,valid=dvalid,mask=maskgen);allfiles.append(zpath)
  if frac<.90:
   eligible=False;rows.append(row);continue
  g=gray[Y,X];yy,xx=np.where(m);width=int(xx.max()-xx.min()+1)
  d0,gr=gauge(g,lo,hi,width);rev,rg=gauge(g,lo,hi,width,-1);row.update(gauge=gr,reversedSignDiagnostic=rg)
  valid=np.zeros(m.shape,bool);valid[Y,X]=True
  Z,com,nd=e9.integrate(valid,N,v['labels'],Y,X,lo,hi,True)
  C,cd=joint(N,v['labels'],Y,X,d0,m.shape);row['normalOnlyDiagnostics']=nd;row['jointDiagnostics']=cd
  row['arms']={}
  for arm,z in zip(ARMS,[hi,(lo+hi)/2,Z,d0,C]):
   shape=m.shape;dm=np.full(shape,np.nan,np.float32);dm[Y,X]=z/cam['scale'];p=out/f'{arm}-{k:02d}.npz';np.savez_compressed(p,depth_m=dm,valid=valid);allfiles.append(p);vi=np.maximum(lo-z,0)+np.maximum(z-hi,0);row['arms'][arm]=dict(file=p.name,sha256=sha(p),intervalViolationRate=float((vi>1e-6).mean()),intervalViolationMeanMm=float(vi.mean()/cam['scale']*1000))
  row['wallSeconds']=time.perf_counter()-t;rows.append(row);print('fit camera',k,'common',len(Y),frac,'gauge',gr['scalePxPerP10P90'],gr['offsetPx'],flush=True)
 fr=dict(scope='two source-generated depth maps and exact preexisting AI normal observations; no truth',eligible=bool(eligible and len(rows)==2 and all('arms' in r for r in rows)),protocolSHA256=sha(ROOT/'protocol.json'),fitSourceSHA256=sha(ROOT/'fit_depth.py'),sourceObservationSHA256=sha(d/'receipt.json'),inputDepths=[dict(path=str(x.resolve()),sha256=sha(x)) for x in paths],arms=ARMS,rows=rows,files={str(p.relative_to(ROOT)):sha(p) for p in allfiles})
 (out/'freeze.json').write_text(json.dumps(fr,indent=2,allow_nan=False));print('Freeze',sha(out/'freeze.json'),'eligible',fr['eligible'],flush=True)
if __name__=='__main__':main()
