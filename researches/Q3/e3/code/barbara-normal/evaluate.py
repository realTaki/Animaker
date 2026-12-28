"""Independent actual authored source corner-normal target, only after frozen candidate."""
from pathlib import Path
import json,hashlib,sys,os
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from preflight import geom,camera,unit,SIZE,SC,S
from blend import digest
D=Path(__file__).resolve().parent
HELD=[(15,18),(75,-12),(135,15),(195,-18),(255,12),(315,-15)]
LIGHTS=[(-.45,.65,.85),(.55,-.25,.8)]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def verify():
 f=json.loads((D/'candidate-freeze.json').read_text());assert all(sha(D/n)==h for n,h in f['files'].items()) and not list((D/'evaluation').iterdir())
 return f
def raster(P,F,cam):
 q=P@cam.T;uv=q[:,:2]*[SC,-SC]+SIZE/2;depth=np.full((SIZE,SIZE),-np.inf);tri=np.full((SIZE,SIZE),-1,np.int32);wgt=np.zeros((SIZE,SIZE,3))
 for i,f in enumerate(F):
  t=uv[f];lo=np.maximum(np.floor(t.min(0)).astype(int),0);hi=np.minimum(np.ceil(t.max(0)).astype(int),SIZE-1)
  if np.any(lo>hi):continue
  x0,y0=lo;x1,y1=hi;X,Y=np.meshgrid(np.arange(x0,x1+1)+.5,np.arange(y0,y1+1)+.5);u=t[1]-t[0];v=t[2]-t[0];det=u[0]*v[1]-u[1]*v[0]
  if abs(det)<1e-12:continue
  dx,dy=X-t[0,0],Y-t[0,1];b=(dx*v[1]-dy*v[0])/det;c=(u[0]*dy-u[1]*dx)/det;a=1-b-c;d=a*q[f[0],2]+b*q[f[1],2]+c*q[f[2],2];z=depth[y0:y1+1,x0:x1+1]
  m=(a>=-1e-9)&(b>=-1e-9)&(c>=-1e-9)&(d>z);z[m]=d[m];tri[y0:y1+1,x0:x1+1][m]=i;wgt[y0:y1+1,x0:x1+1][m]=np.stack([a,b,c],axis=2)[m]
 return depth,tri,wgt
def actual_authored():
 d=json.loads((S/'private-geometry-arrays.json').read_text());return unit(np.concatenate([np.asarray(o['N'],float)[...,[0,2,1]]*[1,1,-1]for o in d]))
def image(P,F,I,N,cam,dep,tri,wgt,light):
 m=tri>=0;out=np.full((SIZE,SIZE,3),[242,240,238],np.uint8);Nw=N[tri[m]]
 n=unit(np.sum(Nw*wgt[m,:,None],axis=1)@cam.T);n=np.where(n[:,2:]<0,-n,n)
 shade=.42+.58*np.maximum(n@unit(np.asarray(light,float)),0.);S=np.full((SIZE,SIZE),np.nan);S[m]=shade
 base=np.where((I[tri[m]]<4)[:,None],[166,147,204],[187,180,182]);out[m]=np.clip(np.round(shade[:,None]*base),0,255).astype(np.uint8)
 return out,S
def main():
 fz=verify();d=np.load(D/'candidate/normal-fields.npz');r=json.loads((D/'candidate/fit-receipt.json').read_text());P,F,I=geom();assert digest(P,F,I)==r['geometryDigest'] and sha(S/'private-geometry-arrays.json')==r['actualSourceGeometrySHA256']
 A=d['A'];B=d['B'];Q=d['changed'];U=actual_authored();assert U.shape==A.shape
 assert np.array_equal(Q,np.any(A!=B,axis=2)) and np.array_equal(A[~d['allowed']],B[~d['allowed']])and np.array_equal(A[d['protected']],B[d['protected']])
 assert np.all(I[np.any(Q,axis=1)]==0)
 active=np.any(Q,axis=1);ang=lambda a,b:np.degrees(np.arccos(np.clip(np.sum(a*b,axis=1),-1,1)))
 old=ang(A[Q],U[Q]);new=ang(B[Q],U[Q]);ma=[]
 qa=os.environ['ANIMAKER_QA_DIR']
 sys.path.insert(0,qa);from strict_crossing_gate import cross_exact
 pairs={}
 for i,j in [(0,1),(2,0),(2,1),(3,0),(3,1)]:
  f=F[I==i];g=F[I==j];q=cross_exact(P,f,P,g);pairs[f'{i}-{j}']={'count':len(q),'actualPairIDsSHA256':hashlib.sha256(np.ascontiguousarray(q).tobytes()).hexdigest()}
 W=195;H=215;cols=6;board=Image.new('RGB',(cols*W+130,6*H+80),(247,247,246));dr=ImageDraw.Draw(board);ft=ImageFont.truetype('DejaVuSans.ttf',14);fs=ImageFont.truetype('DejaVuSans.ttf',11)
 dr.text((8,4),'Actual Barbara front shell normal field: authored source vs area normals A vs compatible geometry-only blend B.',font=ft,fill='black')
 dr.text((8,23),'Identical physical P/I, all original contacts preserved. Held true camera crops, two matched lights.',font=fs,fill='black')
 summaries=[]
 for v,ang0 in enumerate(HELD):
  cam=camera(*ang0);dep,tri,wgt=raster(P,F,cam);vis=tri>=0;roi=vis&active[np.maximum(tri,0)];nn=int(roi.sum());count=np.argwhere(roi)
  if nn:
   lo=np.maximum(count.min(0)-24,0);hi=np.minimum(count.max(0)+25,SIZE);size=max(hi-lo,default=100);size=max(size,120);cent=(lo+hi)//2;lo=np.maximum(cent-size//2,0);hi=np.minimum(lo+size,SIZE)
  else:lo=np.array([0,0]);hi=np.array([SIZE,SIZE])
  x=130+v*W;dr.text((x+4,60),f'{ang0[0]}°/{ang0[1]}° · ROI {nn}',font=fs,fill='black');lightres=[]
  for l,light in enumerate(LIGHTS):
   im0,s0=image(P,F,I,U,cam,dep,tri,wgt,light);ia,sa=image(P,F,I,A,cam,dep,tri,wgt,light);ib,sb=image(P,F,I,B,cam,dep,tri,wgt,light)
   assert np.array_equal(ia[~roi],ib[~roi])
   result={'light':l,'A_MAE':float(np.mean(abs(sa[roi]-s0[roi])))if nn else None,'B_MAE':float(np.mean(abs(sb[roi]-s0[roi])))if nn else None,'ROIvisiblePixels':nn,'outsideROIAAndBPixelExact':True}
   lightres.append(result)
   for j,(nm,im)in enumerate([('Authored',im0),('Area A',ia),('Blend B',ib)]):
    y=80+(3*l+j)*H;crop=Image.fromarray(im[lo[0]:hi[0],lo[1]:hi[1]]);crop.thumbnail((185,185));board.paste(crop,(x+(W-crop.width)//2,y+(H-crop.height)//2))
    if v==0:dr.text((6,y+85),f'{nm} · L{l+1}',font=ft,fill='black')
  summaries.append({'angle':ang0,'visibleROI':nn,'actualGeometryTriangleIDDepthShared':True,'lights':lightres});print(ang0,nn,lightres,flush=True)
 vals=[]
 for l in range(2):
  t=[q['lights'][l]for q in summaries if q['visibleROI']];wp=sum(x['ROIvisiblePixels']for x in t);vals.append({'light':l,'ROIvisiblePixelsTotal':wp,'A_MAE':sum(x['A_MAE']*x['ROIvisiblePixels']for x in t)/wp if wp else None,'B_MAE':sum(x['B_MAE']*x['ROIvisiblePixels']for x in t)/wp if wp else None})
 regress=[q['B_MAE']-q['A_MAE']for v in summaries for q in v['lights']if q['ROIvisiblePixels']]
 gate={'actualGeometryAndPreservedNormalField':bool(r['AHairFiniteUnit']and r['BHairFiniteUnit']and r['protectedCornersUnchanged']and r['nonactiveCornersExact']and all(q['actualGeometryTriangleIDDepthShared']and all(t['outsideROIAAndBPixelExact']for t in q['lights'])for q in summaries)),
       'observableHeldROI':sum(q['visibleROI']>0 for q in summaries)>=3 and sum(q['visibleROI']for q in summaries)>=100,
       'changedCornerMeanAngleGain':bool(len(old) and new.mean()<=.9*old.mean()),
       'light1PixelMAEGain':vals[0]['B_MAE'] is not None and vals[0]['B_MAE']<=.9*vals[0]['A_MAE'],
       'light2PixelMAEGain':vals[1]['B_MAE'] is not None and vals[1]['B_MAE']<=.9*vals[1]['A_MAE'],
       'noHeldLightViewRegression':bool(regress and max(regress)<=.03)}
 out={'scope':'known physical source geometry fixed, actual authored corner normals independently held target. Front broad-shell overlap only. No root geometry or AI reconstruction.','candidate':r,'actualOriginalUnchangedContactPairs':pairs,'actualChangedCornerAngleMeanDegrees':{'A':float(old.mean())if len(old)else None,'B':float(new.mean())if len(new)else None},'held':summaries,'actualHeldPixelWeighted':vals,'maxPerViewLightMAERegression':float(max(regress))if regress else None,'gate':gate,'numericPass':all(gate.values()),'visualReview':'pending independent review','freezeSHA256':sha(D/'candidate-freeze.json')}
 (D/'evaluation/receipt.json').write_text(json.dumps(out,indent=2,allow_nan=False));board.save(D/'evaluation/held-source-vs-normals-private.jpg',quality=91);print(vals,gate,'PASS',out['numericPass'])
if __name__=='__main__':main()
