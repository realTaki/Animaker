"""Appearance-only fixed semantic paint field from actual source observations.
True current physical mesh is held fixed. Rasterize actual model skin to
associate registered source RGB (not source depth) to actual 3D positions.
Fit one smooth symmetric upper/lower shade boundary on source frames
0,+50,+80,140; 190/210 are not used by appearance fit, but were used earlier
for geometry/camera, so NOT new blind geometry views. No camera-conditioned
shader, no new mesh. Skin/shadow color material only, separately gray-clay.
"""
import os
from pathlib import Path
import json,hashlib,numpy as np
from PIL import Image
from scipy.optimize import least_squares
from scipy.ndimage import binary_erosion
from scipy.special import expit
BASE=Path(__file__).resolve().parents[4];D=Path(os.environ.get('ANIMAKE_WILLOW_STUDY_DIR',str(BASE/'dist/face-semantic-study')));S=.414/350;W,H=280,350
parts=json.loads((D/'continuous-face-features-mesh.json').read_text());cam=json.loads((D/'continuous-base-source-observations.json').read_text())['camera']
def raster(f):
 a=np.deg2rad(cam[str(f)]['yaw']);shift=cam[str(f)]['shiftX'];right=np.array([np.cos(a),0,-np.sin(a)]);toward=np.array([np.sin(a),0,np.cos(a)])
 dep=np.full((H,W),-np.inf);owner=np.full((H,W),-1);pos=np.zeros((H,W,3));nor=np.zeros_like(pos)
 for j,p in enumerate(parts):
  P=np.asarray(p['P'],np.float32).astype(float);N=np.asarray(p['N'],np.float32).astype(float);F=np.asarray(p['F'],int)
  X=np.c_[140+shift+P@right/S,175-(P[:,1]-1.615)/S];Z=P@toward
  for tr in F:
   t=X[tr];mat=np.c_[t[1]-t[0],t[2]-t[0]];det=np.linalg.det(mat)
   # world +view-facing -> negative image projected y-down area.
   if det>=-1e-7:continue
   x0=max(0,int(np.floor(t[:,0].min()-.5)));x1=min(W,int(np.ceil(t[:,0].max()+.5)));y0=max(0,int(np.floor(t[:,1].min()-.5)));y1=min(H,int(np.ceil(t[:,1].max()+.5)))
   if x1<=x0 or y1<=y0:continue
   yy,xx=np.mgrid[y0:y1,x0:x1];xy=np.c_[xx.ravel()+.5,yy.ravel()+.5];q=(xy-t[0])@np.linalg.inv(mat).T;ww=np.c_[1-q.sum(1),q]
   zz=ww@Z[tr];good=(ww.min(1)>=-1e-7)&(zz>dep[yy.ravel(),xx.ravel()]);yy=yy.ravel()[good];xx=xx.ravel()[good];fw=ww[good]
   dep[yy,xx]=zz[good];owner[yy,xx]=j;pos[yy,xx]=fw@P[tr];N1=fw@N[tr];nor[yy,xx]=N1/np.linalg.norm(N1,axis=1)[:,None]
 im=np.asarray(Image.open(D/f'source-bare-{f}.jpg').resize((W,H)).convert('RGB'),int);m=np.asarray(Image.open(D/f'base-source-mask-f{f}.png'))>128
 r,g,b=im.transpose(2,0,1)
 lit=(r>=238)&(g>=215)&(b>=190)&(r-b>=12)&(r-g>=7)
 shade=(r>=205)&(r<=237)&(g>=170)&(g<=207)&(b>=150)&(b<=190)&(r-g>=22)&(g-b>=12)
 yy,xx=np.mgrid[:H,:W]
 valid=binary_erosion(m,iterations=2)&(owner==0)&(yy>=45)&(yy<321)&(lit|shade)&(yy%2==0)&(xx%2==0)
 p=pos[valid];theta=np.arctan2(p[:,0],p[:,2]);y=175-(p[:,1]-1.615)/S;label=shade[valid].astype(float)
 return theta,y,label,im[valid],nor[valid],owner,valid
train=[0,50,80,140];check=[190,210]
def unpack(theta,c):
 co=np.cos(theta);u=c[0]+c[1]*co+c[2]*np.cos(2*theta)+c[3]*np.cos(3*theta)
 l=c[4]+c[5]*co+c[6]*np.cos(2*theta)
 return u,l
def prob(theta,y,c):
 u,l=unpack(theta,c);return expit((y-u)/2.4)*expit((l-y)/2.4)
def main():
 data={f:raster(f)for f in train+check}
 th=np.concatenate([data[f][0] for f in train]);y=np.concatenate([data[f][1]for f in train]);lb=np.concatenate([data[f][2]for f in train])
 init=np.array([247,41,0,0,293.5,24.5,-2.]);theta=np.linspace(-np.pi,np.pi,180)
 w=np.where(lb>0,np.sqrt(len(lb)/max(1,2*lb.sum())),np.sqrt(len(lb)/max(1,2*(len(lb)-lb.sum()))))
 def res(c):
  p=prob(th,y,c);u,l=unpack(theta,c)
  # small symmetric original field; enforce separated boundaries smoothly.
  return np.r_[w*(p-lb),.1*(c-init),.3*np.maximum(0,12-(l-u))]
 fit=least_squares(res,init,bounds=([210,5,-35,-20,260,-10,-28],[280,65,35,20,330,45,28]),max_nfev=100)
 def scores(f,c):
  theta,y,z,rgb,n,*_=data[f];p=prob(theta,y,c);old=np.clip((n@np.array([0,1,.21])/np.linalg.norm([0,1,.21])+.34)/.17,0,1);old=1-(old*old*(3-2*old));m=z>0;A=p>=.5;B=old>=.5
  def stats(x):
   return {'balancedAccuracy':float(((x[m]).mean()+(~x[~m]).mean())/2),'shadeIoU':float((x&m).sum()/max(1,(x|m).sum())),'accuracy':float((x==m).mean())}
  return {'samples':len(z),'shadowLabels':int(m.sum()),'physicalNormalDisplay':stats(B),'fixedSourceMaterialField':stats(A),'probMeanAbsError':float(abs(p-z).mean())}
 rgb=np.concatenate([data[f][3]for f in train]);colLit=np.round(np.median(rgb[lb==0],axis=0)).astype(int);colShade=np.round(np.median(rgb[lb==1],axis=0)).astype(int)
 receipt={'scope':'Actual source RGB appearance inference on fixed true local physical model, no source depth/geometry, no camera-conditioned shader. Check frames excluded only from shade fit; prior camera/geometry history observed. No hair/face geometry or production change.',
 'fixedGlbSha256':hashlib.sha256((D/'continuous-face-features.glb').read_bytes()).hexdigest(),'train':train,'checkAppearanceOnly':check,'coefficientsPx':fit.x.tolist(),'colorsRGB':{'lit':colLit.tolist(),'shade':colShade.tolist()},'solverSuccess':bool(fit.success),'fitEvaluations':fit.nfev,
 'metrics':{f:scores(f,fit.x)for f in train+check},'fixedField':'shadow probability = sigmoid((y-upper(theta))/2.4)*sigmoid((lower(theta)-y)/2.4), theta=atan2(world x,world z), y=175-(world y-1.615)/S; upper uses cos up to order3, lower order2. Both colors fixed.'}
 (D/'continuous-fixed-shade-receipt.json').write_text(json.dumps(receipt,indent=2)+'\n');print(receipt)
if __name__=="__main__":main()
