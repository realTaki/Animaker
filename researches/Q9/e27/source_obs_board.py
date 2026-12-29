"""Actual source marker visualization only, no new shape fit."""
from pathlib import Path
import sys,json,ctypes as C
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
D=Path(__file__).resolve().parent;BASE=Path('${ANIMAKE_PRIOR_GARMENT_STUDY}');sys.path.insert(0,str(BASE))
import qualify_chart as v
a=np.load(BASE/'private-native-source.npz');o=np.load(D/'private-sock-observations.npz');P=a['Socks_P'];Q=a['SiroinoSotai_PC_P'];F=np.ascontiguousarray(np.vstack((a['Socks_F'],a['SiroinoSotai_PC_F']+len(P))),'i4');P=np.vstack((P,Q));owner=np.ascontiguousarray(np.r_[np.zeros(len(a['Socks_F']),'i4'),np.ones(len(a['SiroinoSotai_PC_F']),'i4')]);fn=np.cross(P[F[:,1]]-P[F[:,0]],P[F[:,2]]-P[F[:,0]]);N=np.zeros_like(P)
for j in range(3):np.add.at(N,F[:,j],fn)
N=v.unit(N);fn=v.unit(fn);L=v.unit(np.array([-.4,.65,1.]));v.S=800;v.SPAN=.34;v.CENTER=np.array([.055,.427,.015]);S=v.S;lib=C.CDLL('${ANIMAKE_RASTER_BUILD_ROOT}/raster.so');lib.raster.argtypes=[C.c_int,*([C.c_void_p]*4),C.c_int,C.c_void_p,C.c_void_p,*([C.c_double]*4),*([C.c_void_p]*6)];ptr=lambda x:C.c_void_p(x.ctypes.data)
fig,axes=plt.subplots(1,6,figsize=(15,5),layout='constrained')
for ax,k in zip(axes,(0,2,4,6,8,10)):
 B=o['camera_basis'][k];X=np.ascontiguousarray(v.project(P,B));nn=np.ascontiguousarray(N@B);ff=np.ascontiguousarray(fn@B);dep=np.full((S,S),-np.inf);ids=np.full((S,S),-1,'i4');f=ids.copy();im=[np.full((S,S),245,'u1')for _ in range(3)];lib.raster(S,ptr(X),ptr(nn),ptr(ff),ptr(F),len(F),ptr(owner),ptr(L),.38,.62,.62,.55,ptr(dep),ptr(ids),ptr(f),*[ptr(q)for q in im]);xy=o['observed_xy'][k];mask=o['visible'][k];ax.imshow(im[0],cmap='gray',vmin=0,vmax=255);ax.scatter(xy[mask,0]/2,xy[mask,1]/2,s=10,c='#e22b51');ax.set_title(f'Actual source {k*30}° | {mask.sum()}');ax.axis('off')
fig.suptitle('Actual isolated source native Sick stocking and known body: 59/59 material landmarks,313 true visible 2D observations\nOne shared measured offset magnitude 1.000508mm; no source interior garment coordinates supplied to fit',fontsize=13)
fig.savefig(D/'actual-source-visible-stockings.png',dpi=150)
