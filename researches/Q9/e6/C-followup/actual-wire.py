"""Actual exported native pose comparison around the historically diagnosed face209."""
import sys,numpy as np,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from pathlib import Path
D=Path(__file__).resolve().parent;ROOT=D.parent;sys.path.insert(0,str(Path(sys.argv[1])/'base/qa'));sys.path.insert(0,str(ROOT))
from posed_glb import PosedGLB
from local_control import prepare
z=prepare(Path(sys.argv[1]));F=z['GF'];faces=z['faces'];world={}
for k in ('source','B','C'):
 p=(D if k=='C'else ROOT)/'private'/f'{k}.glb';m=PosedGLB(p);g=next(q.points for q in m.parts(morphs={'Chest_L':1.,'Spine_L':1.},clip='Bend',time=1)if q.name=='garment/0')
 raw=np.load(p.parent/f'{k}-raw-map.npz')['garment_raw'];_,ix=np.unique(raw,return_index=True);world[k]=g[ix]*1000
fig,axs=plt.subplots(2,3,figsize=(12,7));base=world['source'];c=base[F[209]].mean(0)
for row,yaw in enumerate((0,65)):
 a=np.deg2rad(yaw);right=np.array([np.cos(a),0,-np.sin(a)]);up=np.array([0,1,0]);near=np.array([np.sin(a),0,np.cos(a)]);proj=np.stack((right,up),axis=1)
 q=(base-c)@proj;qq=q[F[faces]].reshape(-1,2);mmin,mmax=qq.min(0)-3,qq.max(0)+3
 for col,k in enumerate(('source','B','C')):
  p=world[k];ax=axs[row,col];x=(p-c)@proj;tri=x[F[faces]];order=np.argsort(((p-c)@near)[F[faces]].mean(1))
  pc=PolyCollection(tri[order],facecolors='#c7dce4',edgecolors='#416c80',linewidths=.35,alpha=.80);ax.add_collection(pc)
  face=x[F[209]];ax.add_collection(PolyCollection([face],facecolors='#efa766',edgecolors='#ad3a26',linewidths=1.8));v=p[F[209]]
  area=np.linalg.norm(np.cross(v[1]-v[0],v[2]-v[0]))/2
  ax.set(xlim=(mmin[0],mmax[0]),ylim=(mmin[1],mmax[1]),aspect='equal');ax.set_title(f'{k}: actual face209 {area:.3f} mm² | yaw {yaw}°',fontsize=10);ax.set_xticks([]);ax.set_yticks([])
fig.suptitle('Actual native posed navel patch — historical combined 1+1 / bend (not fresh holdout)',fontsize=14)
fig.tight_layout();fig.savefig(D/'actual-local-wire.png',dpi=145);plt.close(fig)
