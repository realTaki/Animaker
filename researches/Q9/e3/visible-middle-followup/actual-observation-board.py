"""Actual source-native calibrated visible training labels, fixed observation receipt; no model fit."""
import json,sys,ctypes as C,numpy as np
from pathlib import Path
D=Path(__file__).resolve().parent
sys.path.insert(0,'${ANIMAKE_CC0_SOURCE_ROOT}')
from donor_probe import patch_assets,mesh_data
from qualify_visibility import project,S,ANGLES,ptr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
def unit(p):return p/np.maximum(np.linalg.norm(p,axis=-1,keepdims=True),1e-15)
d=mesh_data(patch_assets()[0]['PC_akane.fbx']);P=[];F=[];o=0;owner=[]
for n,g in d.items():P.append(g['P']);F.append(g['T']+o);o+=len(g['P']);owner.append(np.ones(len(g['T']),'i4')if n=='C_armcover'else np.zeros(len(g['T']),'i4'))
P=np.vstack(P);F=np.ascontiguousarray(np.vstack(F),'i4');owner=np.concatenate(owner).astype('i4')
lib=C.CDLL(sys.argv[1]);lib.raster.argtypes=[C.c_int,*([C.c_void_p]*4),C.c_int,C.c_void_p,C.c_void_p,*([C.c_double]*4),*([C.c_void_p]*6)]
marks=json.load(open(D/'visibility-qualification.json'))['observed'];fig,axs=plt.subplots(1,5,figsize=(16,4.4),layout='constrained')
for ax,ang in zip(axs,ANGLES):
 X,B=project(P,ang);n=np.cross(P[F[:,1]]-P[F[:,0]],P[F[:,2]]-P[F[:,0]]);N=np.zeros_like(P)
 for j in range(3):np.add.at(N,F[:,j],n)
 N=np.ascontiguousarray(unit(N)@B);fn=np.ascontiguousarray(unit(n)@B);L=unit(np.array([-.4,.65,1.]));dep=np.full((S,S),-np.inf);ids=np.full((S,S),-1,'i4');face=ids.copy();ims=[np.full((S,S),245,'u1')for _ in range(3)]
 lib.raster(S,ptr(X),ptr(N),ptr(fn),ptr(F),len(F),ptr(owner),ptr(L),.38,.62,.62,.55,ptr(dep),ptr(ids),ptr(face),*[ptr(q)for q in ims]);ax.imshow(ims[0],cmap='gray',vmin=0,vmax=255)
 for rail,col in [('lower','#e29a43'),('middle','#30a394'),('upper','#e29a43')]:
  xy=[m['xy']for z in marks if z['rail']==rail for m in z['manual_oracle_visible_2D_marks']if m['angle']==ang]
  if xy:
   q=np.array(xy);ax.scatter(q[:,0],q[:,1],s=14,c=col,edgecolors='#202020',linewidths=.32)
 ax.set_title(f'{ang:+d}° about X');ax.set_xlim(60,708);ax.set_ylim(600,168);ax.set_axis_off()
fig.suptitle('Actual calibrated native training views — visible oracle labels only (orange known attachments • teal added middle guide)',fontsize=14)
fig.savefig(D/'actual-observed-rails.jpg',dpi=145);plt.close(fig)
