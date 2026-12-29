"""Post-source-qualification actual marker visualization; no new observations or candidate."""
import numpy as np,ctypes as C,sys,json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
D=Path(__file__).resolve().parent;BASE=Path('${ANIMAKE_ORIGINAL_SKIRT_STUDY}');sys.path.insert(0,str(BASE))
from qualify_chart import source_context,project,unit,S
a=np.load(BASE/'private-native-source.npz');r=np.load(D/'private-rails.npz');d=np.load(D/'private-phase-chart.npz');o=np.load(D/'private-phase-observations.npz');q=json.loads((D/'phase-mark-qualification.json').read_text());mark=o['marks'];details={z['mark_raw_id']:z['phase']for z in q['details']};cols=['#df254c' if details[int(i)]=='peak' else '#146dba' for i in mark]
fig,axes=plt.subplots(2,4,figsize=(14,7.1),layout='constrained');axes=axes.ravel()
for k,ax in enumerate(axes[:2]):
 x=d['chart_A' if k==0 else 'chart_B'];rings=r['ring']
 for j in range(rings.shape[1]):
  p=x[rings[:,j]].copy();p[:,0]=np.unwrap(p[:,0]*2*np.pi)/(2*np.pi)
  co='#df254c' if r['peak'][j] else '#146dba' if r['valley'][j] else '#9da9b3';ax.plot(p[:,0],p[:,1],'-o',color=co,linewidth=1,markersize=1.2)
 ax.set(xlim=(-.05,1.05),ylim=(.36,1.025),xlabel='periodic material u',ylabel='longitudinal v',title=('A prior harmonic phase'if k==0 else 'B fixed true rail phase'));ax.set_aspect('equal')
P,F,owner=source_context(a);lib=C.CDLL('${ANIMAKE_RASTER_BUILD_ROOT}/raster.so');lib.raster.argtypes=[C.c_int,*([C.c_void_p]*4),C.c_int,C.c_void_p,C.c_void_p,*([C.c_double]*4),*([C.c_void_p]*6)];ptr=lambda x:C.c_void_p(x.ctypes.data);F=np.ascontiguousarray(F,'i4');owner=np.ascontiguousarray(owner,'i4');n=np.cross(P[F[:,1]]-P[F[:,0]],P[F[:,2]]-P[F[:,0]]);N=np.zeros_like(P)
for j in range(3):np.add.at(N,F[:,j],n)
n=unit(n);N=unit(N);L=unit(np.array([-.4,.65,1.]))
for ax,k in zip(axes[2:],[0,3,6,9,12,18]):
 B=o['views'][k];X=np.ascontiguousarray(project(P,B));nn=np.ascontiguousarray(N@B);ff=np.ascontiguousarray(n@B);dep=np.full((S,S),-np.inf);own=np.full((S,S),-1,'i4');f=own.copy();im=[np.full((S,S),245,'u1') for i in range(3)]
 lib.raster(S,ptr(X),ptr(nn),ptr(ff),ptr(F),len(F),ptr(owner),ptr(L),.38,.62,.62,.55,ptr(dep),ptr(own),ptr(f),*[ptr(z)for z in im])
 xy=o['observed_xy'][k];ok=o['visible'][k];ax.imshow(im[0],cmap='gray',vmin=0,vmax=255);ax.scatter(xy[ok,0],xy[ok,1],s=12,c=np.array(cols)[ok],edgecolors='white',linewidths=.25);y,t=o['view_labels'][k];ax.set_title(f'Actual source yaw {y}° tilt {t}° | {ok.sum()}');ax.axis('off')
fig.suptitle('Actual hem phase rails: red peaks, blue valleys | 108/108 real visible source mark identities qualified\nOnly the material chart is corrected; no geometry fit or held output yet',fontsize=12)
fig.savefig(D/'actual-phase-source-qualification.png',dpi=150)
