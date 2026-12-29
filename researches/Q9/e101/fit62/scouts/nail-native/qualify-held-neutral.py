"""Fixed held camera visibility source-neutral-only check; no native target positions."""
from pathlib import Path
import sys,json
S=Path(__file__).resolve().parent;sys.path.insert(0,str(S.parents[1]))
from native_body import *
S=Path(__file__).resolve().parent
g=load(raw(),False);assert not g['truth'];P,F=g['P'],g['T'];w=g['nativeWeights']['MiddleDistal_L'];L=(w>.25)&(P[:,0]>.632);sel=L[F].any(1)
center=(.6395,1.1144,-.00475);span=.04;N=768
rows={}
for k in ((-35,45),(35,45),(-50,65),(50,65),(0,45)):
 C=Camera(center,span,*k,(N,N));h,_,d=raster(C(P),F,C.size,one_sided=False);m=(h>=0)&sel[np.maximum(h,0)];y,x=np.where(m)
 rows[str(k)]={'camera':C.describe(),'actualVisibleSelectedPixels':int(m.sum()),'actualUnclippedSelected':bool(len(x)>0 and x.min()>2 and x.max()<N-3 and y.min()>2 and y.max()<N-3),'actualSelectedBboxXY':None if len(x)==0 else [int(x.min()),int(y.min()),int(x.max()),int(y.max())]}
r={'scope':'Neutral original cloud source only, no target observations','sourceFBXSHA':sha(raw()),'actualRows':rows,'qualified':all(v['actualVisibleSelectedPixels']>=500 and v['actualUnclippedSelected']for v in rows.values())}
wr(S/'held-neutral-qualification.json',r);print(r)
