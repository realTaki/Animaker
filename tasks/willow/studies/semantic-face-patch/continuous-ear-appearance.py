#!/usr/bin/env python3
"""Local actual ear appearance coherence + independent iris visibility readout.
Q10 frozen source/portable candidate unchanged; source-guided fixed neutral
ear color on existing true helix/cup topology. Fit only historical 4 RGB
observations, compare 2 historical view checks. No geometry or optics edits.
"""
import os
from pathlib import Path
import json,hashlib,runpy,numpy as np
from PIL import Image
from scipy.ndimage import label,binary_fill_holes,binary_erosion
from scipy.optimize import least_squares
from scipy.special import expit
D=Path(os.environ.get('ANIMAKE_WILLOW_STUDY_DIR',str(Path(__file__).resolve().parents[4]/'dist/face-semantic-study')));S=.414/350
base=runpy.run_path(str(Path(__file__).with_name('continuous-fixed-shade.py')));raster=base['raster'];parts=base['parts'];cams=base['cam']
field=json.loads((D/'continuous-fixed-shade-receipt.json').read_text())
def lin(x):
 x=np.asarray(x,float)/255;return np.where(x<=.04045,x/12.92,((x+.055)/1.055)**2.4)
def srgb(x):return 255*np.where(x<=.0031308,12.92*x,1.055*np.maximum(x,0)**(1/2.4)-.055)
def skin_color(P):
 th=np.arctan2(P[:,0],P[:,2]);y=175-(P[:,1]-1.615)/S;q=np.array(field['coefficientsPx']);a=q[0]+q[1]*np.cos(th)+q[2]*np.cos(2*th)+q[3]*np.cos(3*th);b=q[4]+q[5]*np.cos(th)+q[6]*np.cos(2*th);w=np.clip((expit((y-a)/2.4)*expit((b-y)/2.4)-.35)/.3,0,1);w=w*w*(3-2*w)
 return lin(field['colorsRGB']['lit'])*(1-w[:,None])+lin(field['colorsRGB']['shade'])*w[:,None]
ear=[]
for k in (7,8):
 p=parts[k];P=np.asarray(p['P'],np.float32).astype(float);F=np.asarray(p['F'],int);n=(len(P)-1)//6;assert n==36
 outer=np.r_[np.repeat([0,.18,.38,.50,.20,.04],n),0]
 inner=np.r_[np.repeat([0,0,0,0,.42,.75],n),.88]
 ear.append((P,F,skin_color(P),np.c_[outer,inner]))
def earsamples(f,owner):
 cam=cams[str(f)];a=np.deg2rad(cam['yaw']);shift=cam['shiftX'];right=np.array([np.cos(a),0,-np.sin(a)]);toward=np.array([np.sin(a),0,np.cos(a)])
 dep=np.full((350,280),-np.inf);color=np.zeros((350,280,3));weights=np.zeros((350,280,2));src=np.asarray(Image.open(D/f'source-bare-{f}.jpg').resize((280,350)).convert('RGB'),float)
 for j,(P,F,C,W)in enumerate(ear):
  X=np.c_[140+shift+P@right/S,175-(P[:,1]-1.615)/S];Z=P@toward
  for tr in F:
   t=X[tr];M=np.c_[t[1]-t[0],t[2]-t[0]]
   if np.linalg.det(M)>=-1e-7:continue
   x0=max(0,int(np.floor(t[:,0].min()-.5)));x1=min(280,int(np.ceil(t[:,0].max()+.5)));y0=max(0,int(np.floor(t[:,1].min()-.5)));y1=min(350,int(np.ceil(t[:,1].max()+.5)))
   if x1<=x0 or y1<=y0:continue
   yy,xx=np.mgrid[y0:y1,x0:x1];q=(np.c_[xx.ravel()+.5,yy.ravel()+.5]-t[0])@np.linalg.inv(M).T;ww=np.c_[1-q.sum(1),q];zz=ww@Z[tr]
   go=(ww.min(1)>=-1e-7)&(zz>dep[yy.ravel(),xx.ravel()])&(owner[yy.ravel(),xx.ravel()]==7+j);Y=yy.ravel()[go];X1=xx.ravel()[go];w=ww[go];dep[Y,X1]=zz[go]
   weights[Y,X1]=w@W[tr];color[Y,X1]=w@(C[tr]*(1-W[tr].sum(1)[:,None]))
 # Good RGB observations only; no source ink or background or optical pixels.
 R,G,B=src.transpose(2,0,1);good=(R>=205)&(G>=164)&(B>=145)&(R-B>=11)&(R-G>=5)&(G-B>=5)
 # Approximate source near-ear ROIs: source outer ear location directly
 # observed by original source frames, not inferred from current mesh.
 boxes={0:[(7,207,248),(8,32,73)],50:[(7,173,222)],80:[(7,110,157)],140:[(7,25,80),(8,204,252)],190:[(8,100,153)],210:[(8,45,101)]}
 yy,xx=np.mgrid[:350,:280];roi=np.zeros_like(owner,bool)
 for k,x0,x1 in boxes[f]:roi|=(owner==k)&(xx>=x0)&(xx<x1)&(yy>=178)&(yy<=242)
 m=np.asarray(Image.open(D/f'base-source-mask-f{f}.png'))>128
 sel=roi&good&binary_erosion(m,iterations=1)&np.isfinite(dep)
 return src[sel],color[sel],weights[sel],sel
def irissamples(f,owner,thresh):
 im=np.asarray(Image.open(D/f'source-bare-{f}.jpg').resize((280,350)).convert('RGB'),int);R,G,B=im.transpose(2,0,1);yy,xx=np.mgrid[:350,:280]
 m=(B-R>=thresh)&(B-G>=3)&(G-R>=3)&(yy>=161)&(yy<=207)
 m=binary_fill_holes(m);comp,n=label(m);rs=[]
 for z in range(1,n+1):
  s=comp==z
  if s.sum()<12:continue
  x=xx[s];y=yy[s];rs.append((s,np.array([x.mean(),y.mean()])))
 # Match distinct actual visible fixed iris material region to independently
 # color-observed source region by nearest centroid, with explicit absent.
 out=[];used=set()
 for i,k in enumerate((3,6)):
  a=owner==k;ax=xx[a];ay=yy[a]
  if not len(ax):
   out.append({'physicalIris':k,'actualPixels':0,'sourceObserved':False});continue
  cen=np.array([ax.mean(),ay.mean()]);r=[(float(np.linalg.norm(c-cen)),j)for j,(m,c)in enumerate(rs)if j not in used]
  if not r or min(r)[0]>22:
   out.append({'physicalIris':k,'actualPixels':int(a.sum()),'sourceObserved':False});continue
  dist,j=min(r);used.add(j);s,c=rs[j];sx=xx[s];sy=yy[s]
  out.append({'physicalIris':k,'sourceObserved':True,'sourcePixels':int(s.sum()),'actualPixels':int(a.sum()),'sourceWH':[int(sx.max()-sx.min()+1),int(sy.max()-sy.min()+1)],'actualWH':[int(ax.max()-ax.min()+1),int(ay.max()-ay.min()+1)],'centroidErrorPx':dist,'samePixelIoU':float((a&s).sum()/(a|s).sum())})
 return out
def main():
 F=[0,50,80,140,190,210];A={};Ii={};old=np.asarray(Image.open(D/'continuous-portable-shade-actual.png').convert('RGB'),float);oldmetrics={}
 for k,f in enumerate(F):
  *_,owner,_=raster(f);A[f]=earsamples(f,owner);Ii[f]={str(t):irissamples(f,owner,t)for t in (8,12,16)}
  src,C,W,sel=A[f];oldmetrics[f]=float(np.abs(old[700:1050,k*280:(k+1)*280][sel]-src).mean())
 train=F[:4];rgb=np.concatenate([A[f][0]for f in train]);C=np.concatenate([A[f][1]for f in train]);W=np.concatenate([A[f][2]for f in train])
 def calc(C,W,q):return srgb(np.clip(C+W@lin(q.reshape(2,3)),0,1))
 init=np.array([239,215,197,228,192,174],float);fit=least_squares(lambda q:np.r_[(calc(C,W,q)-rgb).ravel(),0.8*(q-init)],init,bounds=([205,170,150,195,150,128],[252,240,224,248,232,220]),loss='soft_l1',f_scale=7,max_nfev=80)
 sc={}
 for f in F:
  src,C,W,sel=A[f];sc[f]={'actualSourceEarSamples':len(src),'oldOrdinaryPBRActualRgbMAE':oldmetrics[f],'newPredictedFixedEarFieldRgbMAE':float(np.abs(calc(C,W,fit.x)-src).mean())}
 # Linear glTF vertex colors fixed on each actual ear P, exact root skin color,
 # original physical material shape relief remains immutable.
 new=[]
 for P,indices,C,W in ear:new.append((C*(1-W.sum(1)[:,None])+W@lin(fit.x.reshape(2,3))).astype(np.float32))
 assert all(np.isfinite(x).all()and x.min()>=0 and x.max()<=1 for x in new)
 np.savez(D/'continuous-ear-appearance-colors.npz',right=new[0],left=new[1])
 r={'scope':'Source-guided fixed ear color with unchanged actual attached pinna geometry. Source ear skin RGB clear observations only, historical camera approximation; no source ink copy, no geometry/optics changes or full likeness. Iris physical visibility diagnosis separately using blue source masks with threshold sensitivity, no eye fit.',
 'inputGlbSha256':hashlib.sha256((D/'continuous-portable-shade.glb').read_bytes()).hexdigest(),'fixedEarTrainFrames':train,'appearanceChecks':F[4:],'fitColorsSRGB':fit.x.reshape(2,3).tolist(),'solverSuccess':bool(fit.success),'earAppearance':sc,'trueIrisVisibilityDiagnostic':Ii,'earFixedRootColor':'exact same original semantic skin material equation, glTF linear vertex colors; all root weight zero','sourceMaskThresholds':[8,12,16]}
 def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
 (D/'continuous-ear-appearance-receipt.json').write_text(json.dumps(r,indent=2)+'\n')
 print('ear',r['fitColorsSRGB'],sc)
 for f in F:print('IRIS',f,Ii[f]['12'])
if __name__=="__main__":main()
