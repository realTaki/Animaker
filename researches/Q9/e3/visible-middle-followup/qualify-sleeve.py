"""Read-only actual native Akane separate sleeve topology/UV chart qualification."""
from pathlib import Path
import sys,numpy as np,collections,json,hashlib
sys.path.insert(0,'${ANIMAKE_CC0_SOURCE_ROOT}')
from donor_probe import patch_assets,mesh_data,components
from inspect_fbx import FBX,text
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
D=Path(__file__).resolve().parent
raw=patch_assets()[0]['PC_akane.fbx'];d=mesh_data(raw);g=d['C_armcover'];f=FBX(raw)
o={int(x.props[0]):x for x in f.tree('Objects').kids if x.props and isinstance(x.props[0],int)}
ch=collections.defaultdict(list)
for c in f.tree('Connections').kids:
 if c.name=='C'and len(c.props)>=3 and isinstance(c.props[1],int)and isinstance(c.props[2],int):ch[c.props[2]].append(c.props[1])
mid=next(i for i,m in o.items()if m.name=='Model'and text(m.props[1])=='C_armcover');geo=next(o[i]for i in ch[mid]if i in o and o[i].name=='Geometry')
uv=geo.first('LayerElementUV');Q=uv.value('UV').reshape(-1,2)[uv.value('UVIndex')].reshape(-1,4,2)
P=g['P'];F=np.array(g['F']);U=np.round(Q,8);C=components(P,F)
sel=C[0]['rawFaceIndices'];F0=F[sel];U0=U[sel]
# actual UV seam graph uses matching physical and matching UV corners, not invented edge loops.
edge=collections.defaultdict(list)
for i,(ff,uu) in enumerate(zip(F0,U0)):
 for k,l in ((0,1),(1,2),(2,3),(3,0)):
  a,b=int(ff[k]),int(ff[l]);ua,ub=tuple(uu[k]),tuple(uu[l])
  if a>b:a,b=b,a;ua,ub=ub,ua
  edge[(a,b,ua,ub)].append(i)
ii=[]
for e,fs in edge.items():
 if len(fs)==2:ii.extend((fs,fs[::-1]))
gph=coo_matrix((np.ones(len(ii)),tuple(np.asarray(ii).T)),shape=(len(F0),len(F0))).tocsr()
n,lab=connected_components(gph);islands=[]
for j in sorted(range(n),key=lambda j:-(lab==j).sum()):
 ff=F0[lab==j];vv=np.unique(ff);uu=U0[lab==j];name=len(islands)
 islands.append({'label':int(j),'quads':len(ff),'V':len(vv),'bounds_m':np.stack([P[vv].min(0),P[vv].max(0)]).tolist(),'uv_bounds':np.stack([uu.reshape(-1,2).min(0),uu.reshape(-1,2).max(0)]).tolist()})
 print(name,islands[-1])
# source-safe scalar qualification and actual 3-view wire, selected right sleeve only.
fig,axs=plt.subplots(1,4,figsize=(15,4),layout='constrained')
for ax,axis in zip(axs[:3],[(0,1),(0,2),(1,2)]):
 q=P[:,list(axis)]*1000
 for j in range(n):
  ff=F0[lab==j];ax.add_collection(PolyCollection(q[ff],facecolors=plt.cm.tab20(j%20),edgecolors='#484848',linewidths=.35,alpha=.72))
 ax.autoscale();ax.set_aspect('equal');ax.set_title('XYZ'[:-0] if False else str(axis))
for j in range(n):axs[3].add_collection(PolyCollection(U0[lab==j],facecolors=plt.cm.tab20(j%20),edgecolors='#484848',linewidths=.3,alpha=.72))
axs[3].autoscale();axs[3].set_aspect('equal');axs[3].set_title('Actual native UV islands')
fig.suptitle('Akane PC1.1 actual independent C_armcover right sleeve — native quadrilateral/UV charts only')
fig.savefig(D/'source-sleeve-qualification.png',dpi=145)
(D/'source-sleeve-qualification.json').write_text(json.dumps({'source_fbx_sha256':hashlib.sha256(raw).hexdigest(),'mesh':'C_armcover','side_component':'positive X','quads':len(F0),'triangles':2*len(F0),'uv_islands':islands},indent=2)+'\n')
# actual source raw data remains only in private local temp and no raw arrays in published source receipt.
np.savez_compressed(D/'private-sleeve-chart.npz',P=P,F=F,U=U,source_faces=sel,labels=lab)
