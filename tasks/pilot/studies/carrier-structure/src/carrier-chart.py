import numpy as np,json
from pathlib import Path
from scipy.interpolate import PchipInterpolator,CubicSpline
from scipy.optimize import least_squares
source=np.load('study/carrier-source-sagittal.npy')
c=json.load(open('tasks/pilot/profile/pilot-neutral-quads.json'));rest=json.load(open('study/rest-cage.json'));raw=np.asarray(c['vertices'])*1000; p=np.asarray(rest['low'])*1000; F=np.array(c['faces']);I=np.stack((F[:,[0,1,2]],F[:,[0,2,3]]),axis=1).reshape(-1,3)
# Independent smooth source sagittal carrier through observed central outline excluding distinct physical nose feature band.
# 5 mm grid medians before fitting gives source consistency but not interior depth.
centers=[]
for y in np.arange(1455,1626,5):
 if 1485<=y<=1515:continue
 m=abs(source[:,1]-y)<=2.6
 if m.any():centers.append([y,float(np.median(source[m,2]))])
centers=np.asarray(centers)
C=CubicSpline(centers[:,0],centers[:,1],bc_type='natural')
t=raw[I];n=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]);N=np.zeros_like(raw)
for k in range(3):np.add.at(N,I[:,k],n)
N/=np.linalg.norm(N,axis=1)[:,None]
loopids=np.unique(np.concatenate([np.array(r).ravel() for r in c['loops'].values()]))
x,y,z=raw.T;ax=abs(x);ux=ax/65
trusted=(z>20)&(N[:,2]>.36)&(ux>.16)&(ux<.88)&~np.isin(np.arange(len(raw)),loopids)
groups=[trusted&(y>=1470)&(y<=1484),trusted&(y>=1560)&(y<=1610)]
coef=[]
for g,name in zip(groups,['lower','upper']):
 print(name,'trusted',g.sum(),'range',y[g].min() if g.any() else '-',y[g].max() if g.any() else '-')
 fit=least_squares(lambda k:(C(y[g])-k[0]*ux[g]**2-k[1]*ux[g]**4-z[g]),[26.,38.],bounds=(0,100),loss='soft_l1',f_scale=2.)
 print('coef',fit.x,'MAE',np.mean(abs(fit.fun)));coef.append(fit.x)
coef=np.asarray(coef)
def smooth5(t):
 t=np.clip(t,0,1);return t*t*t*(t*(6*t-15)+10)
def carrier(x,y):
 w=smooth5((y-1480)/90)
 a=coef[0][0]*(1-w)+coef[1][0]*w
 b=coef[0][1]*(1-w)+coef[1][1]*w
 u=abs(x)/65
 return C(y)-a*u*u-b*u**4
target=carrier(p[:,0],p[:,1]);m=(abs(p[:,0])<65)&(p[:,1]>1468)&(p[:,1]<1615)&(p[:,2]>20)&(N[:,2]>.25)
for y0 in range(1480,1611,10):
 d=(target-p[:,2])[m&(abs(p[:,1]-y0)<5)]
 print(y0,'n',len(d),'chart delta percentiles',np.quantile(d,[0,.1,.5,.9,1]).round(2) if len(d) else 'none')
Path('study/carrier-chart.json').write_text(json.dumps(dict(sagittalSourceSamples=centers.tolist(),sagittalMethod='natural cubic spline of fixed bilateral source profile 5mm median, nose feature omitted1485..1515',lateralTrustedCounts=[int(x.sum())for x in groups],lateralPrior='original unsculpted authored cage from these two observed height bands; interior not inferred from mask',coefficients=coef.tolist(),rMM=65,transition=[1480,1570]),indent=2))
np.savez('study/carrier-chart-target.npz',targetZmm=target,normal=N,eligible=m,center=C(p[:,1]))
