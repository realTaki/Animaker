"""Known source-neutral forefoot selection, calibrated actual transverse support measurements."""
from native_body import *
def domains(g):
 P=g['P'];F=g['T'];foot=(P[:,0]>0)&(P[:,1]<.122);obs=foot[F].any(1)&(P[F,0].min(1)>0)
 loc=foot&(P[:,2]>BOUND[0])&(P[:,2]<BOUND[1]);core=foot&(P[:,2]>=CORE[0])&(P[:,2]<=CORE[1])
 return foot,obs,loc,core
def cam(k):return Camera(CENTER,SPAN,*k,(N,N))
def isolated(g,P,k):
 _,obs,_,_=domains(g);F=g['T'][obs];C=cam(k);h,_,d=raster(C(P),F,C.size,one_sided=False);return h,d
def isolated_mask(g,P,k):return isolated(g,P,k)[0]>=0
def smooth(t):
 x=np.clip(t,0.,1.);return x*x*(3.-2.*x)
def stationrows():
 z=np.asarray(STATIONS);row=np.rint(N/2+(z-CENTER[2])*N/SPAN-.5).astype(int)
 effective=CENTER[2]+(row+.5-N/2)*SPAN/N
 col=N-1-row
 assert np.allclose(CENTER[2]-(col+.5-N/2)*SPAN/N,effective,atol=1e-14)
 return row,col,effective
def contiguous(a):
 v=np.flatnonzero(a);assert len(v)>=20 and np.all(np.diff(v)==1) and v[0]>0 and v[-1]<N-1,(int(len(v)),int((np.diff(v)>1).sum()))
 return v
def observes(top,side):
 assert top.shape==side.shape==(N,N);rows,cols,z=stationrows();d=SPAN/N;bounds=[];detail=[]
 for r,c,t in zip(rows,cols,z):
  a=contiguous(top[r]);b=contiguous(side[:,c]);xlo,xhi=CENTER[0]+(np.array([a[0],a[-1]+1])-N/2)*d
  yh,yl=CENTER[1]-(np.array([b[0],b[-1]+1])-N/2)*d
  val=[float(xlo),float(xhi),float(yl),float(yh)]
  bounds.append(val);detail.append({'actualPhysicalZStation':float(t),'topPixelRow':int(r),'profilePixelColumn':int(c),'actualTopWidthPixels':int(len(a)),'actualSideHeightPixels':int(len(b)),'actualSupportXY':val})
 return {'actualStationsM':z.tolist(),'actualSupportXYBoundsM':bounds,'actualPhysicalPixelMM':d*1000,'details':detail}
def qual(a,b):
 n=np.asarray(a['actualSupportXYBoundsM']);p=np.asarray(b['actualSupportXYBoundsM']);d=abs(p-n)*1000
 ratio=(p[:,[1,3]]-p[:,[0,2]])/(n[:,[1,3]]-n[:,[0,2]])
 center=((p[:,[0,2]]+p[:,[1,3]])-(n[:,[0,2]]+n[:,[1,3]]))*.5*1000
 out={'actualAbsoluteBoundMovementMM':d.tolist(),'actualSupportWidthHeightRatio':ratio.tolist(),'actualTransverseCenterChangeMM':center.tolist(),'actualChangedBoundsAtLeast05MM':int((d>=.5).sum()),'actualMeanBoundChangeMM':float(d.mean()),'actualMaxBoundChangeMM':float(d.max()),'eligible':bool((d>=.5).sum()>=4 and d.max()>=1.0 and d.max()<=15 and ratio.min()>=.75 and ratio.max()<=1.25 and np.max(abs(center))<=8)}
 return out
