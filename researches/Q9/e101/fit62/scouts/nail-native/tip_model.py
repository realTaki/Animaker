"""Native integrated middle distal tip source-only observation and shape family."""
from pathlib import Path
import sys,json,resource,time
S=Path(__file__).resolve().parent;R=S.parents[1];sys.path.insert(0,str(R))
import native_body as nb
from native_body import *
S=Path(__file__).resolve().parent
KEYS=('Nail_Round_UV1','Nail_Square_UV2','Nail_LongAlmond_UV3');nb.KEYS=KEYS
CENTER=(.6395,1.1144,-.00475);SPAN=.040;N=768;PX=SPAN/N
TRAIN=(('top',(0,90)),('profile',(0,0)))
HELD=((-35,45),(35,45),(-50,65),(50,65),(0,45))
SAMPLES={'top':[-.00775,-.00625,-.00475,-.00325,-.00175],'profile':[1.1119,1.11315,1.1144,1.11565,1.1169]}
AXIAL=(.6385,.6415)
def domains(g):
 P,F=g['P'],g['T'];x=P[:,0];w=g['nativeWeights']['MiddleDistal_L'];L=(w>.25)&(x>.632);C=L&(x>.640);O=(w>.10)&(x>.624);ob=O[F].any(1)&(x[F].min(1)>.620)
 assert (L.sum(),C.sum(),L[F].any(1).sum(),C[F].any(1).sum(),ob.sum())==(70,41,136,86,166)
 return L,C,ob
def cam(k):return Camera(CENTER,SPAN,*k,(N,N))
def draw_obs(g,P,k):
 _,_,ob=domains(g);C=cam(k);F=g['T'][ob];h,_,d=raster(C(P),F,C.size,one_sided=False);return h>=0,h,d
def measure(m,name,rows=None):
 val=[];records=[]
 for v in SAMPLES[name]:
  pos=(v-CENTER[2])/PX+N/2 if name=='top'else -(v-CENTER[1])/PX+N/2
  i=int(round(pos-.5));xs=np.flatnonzero(m[i]);good=len(xs)>25 and xs[-1]<N-3 and np.all(np.diff(xs)==1)
  if not good:raise ValueError(f'{name}: distal support missing/clipped/fragmented row {i}')
  qq=CENTER[2]+(i+.5-N/2)*PX if name=='top'else CENTER[1]-(i+.5-N/2)*PX
  a=CENTER[0]+(xs[-1]+.5-N/2)*PX;val.append(float(a));records.append({'kind':'rowMAXX','pixel':i,'fixedPhysicalM':float(qq),'nativeSupportPx':[int(xs[0]),int(xs[-1])],'valueM':[float(a)]})
 for xx in AXIAL:
  j=int(round(N/2+(xx-CENTER[0])/PX-.5));ys=np.flatnonzero(m[:,j]);good=len(ys)>20 and ys[0]>2 and ys[-1]<N-3 and np.all(np.diff(ys)==1)
  if not good:raise ValueError(f'{name}: axial section missing/clipped/fragmented column {j}')
  t=CENTER[2]+(ys[[0,-1]]+.5-N/2)*PX if name=='top'else CENTER[1]-(ys[[-1,0]]+.5-N/2)*PX
  v=CENTER[0]+(j+.5-N/2)*PX;val.extend(t.tolist());records.append({'kind':'colMINMAX','pixel':j,'fixedPhysicalM':float(v),'nativeSupportPx':[int(ys[0]),int(ys[-1])],'valueM':t.tolist()})
 return val,records
def from_neutral(q):
 r={};allv=[]
 for name,_ in TRAIN:
  a=q['actualObservations'][name];rr=[];vv=[]
  for v in a['terminalRows']:
   x=float(v['distalXM']);vv.append(x);rr.append({'kind':'rowMAXX','pixel':v['row'],'fixedPhysicalM':v['actualCoordM'],'nativeSupportPx':v['actualRunPx'],'valueM':[x]})
  for v in a['widthHeightAtAxialStations']:
   j=v['actualColumn'];ys=np.array(v['actualBoundRows']);t=CENTER[2]+(ys+.5-N/2)*PX if name=='top'else CENTER[1]-(ys[::-1]+.5-N/2)*PX
   vv.extend(t.tolist());rr.append({'kind':'colMINMAX','pixel':j,'fixedPhysicalM':v['actualX_M'],'nativeSupportPx':v['actualBoundRows'],'valueM':t.tolist()})
  r[name]=rr;allv.extend(vv)
 return np.asarray(allv),r
def continuous(p,F,roster):
 # Same exact projected triangle-edge envelope at the physical row/column. No raster optimization noise.
 e=np.vstack((F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]));e=np.unique(np.sort(e,axis=1),axis=0)
 vals=[]
 for name,_ in TRAIN:
  d=2 if name=='top'else 1
  for r in roster[name]:
   i,j=(d,0) if r['kind']=='rowMAXX'else(0,d);v=r['fixedPhysicalM'];x=p[e,i];y=p[e,j];a=(x[:,0]-v)*(x[:,1]-v)<=0;b=a&(x[:,0]!=x[:,1]);u=(v-x[b,0])/(x[b,1]-x[b,0]);q=y[b,0]*(1-u)+y[b,1]*u
   c=a&(x[:,0]==x[:,1]);q=np.r_[q,y[c].ravel()]
   if not len(q):return None
   if r['kind']=='rowMAXX':vals.append(q.max())
   else:vals.extend([q.min(),q.max()])
 return np.asarray(vals)
def smooth(u):
 u=np.clip(u,0.,1.);return u*u*(3-2*u)
def design(g,roster):
 P=g['P'];L,C,O=domains(g);x=P[:,0];z=P[:,2];k=(x-.632)/(float(x[L].max())-.632);s=smooth(k);s[~L]=0.
 # Two actual neutral top axial station support midpoints define local sloping width center.
 rows=roster['top'][-2:];xx=np.array([r['fixedPhysicalM']for r in rows]);vv=np.asarray([r['valueM']for r in rows]);mid=vv.mean(1);rad=(vv[:,1]-vv[:,0])/2
 axis=mid[0]+(x-xx[0])/(xx[1]-xx[0])*(mid[1]-mid[0]);width=np.maximum(.0035,rad[0]+(x-xx[0])/(xx[1]-xx[0])*(rad[1]-rad[0]));q=np.clip((z-axis)/width,-1,1)
 M=np.zeros((len(P),3,4));M[:,0,0]=s*.001;M[:,2,1]=s*(z-axis);M[:,1,2]=s*.001;M[:,0,3]=s*s*q*q*.001
 assert np.all(M[~L]==0)
 return M
