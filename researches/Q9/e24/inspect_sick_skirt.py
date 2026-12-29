"""Read-only authorized actual Sick native skirt chart and separate actual source rig."""
from pathlib import Path
import sys,numpy as np,collections,json,hashlib
sys.path.insert(0,'${ANIMAKE_CC0_SOURCE_ROOT}')
from source_census import nested_fbx
from donor_probe import mesh_data, components
from inspect_fbx import FBX,text
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
D=Path(__file__).resolve().parent
src=nested_fbx('Sick_v1.1.zip');d=mesh_data(src['Cloth.fbx']);s=d['Skirt'];g=s['P'];F=s['T'];f=FBX(src['Cloth.fbx']);o={int(x.props[0]):x for x in f.tree('Objects').kids if x.props and isinstance(x.props[0],int)};ch=collections.defaultdict(list)
for c in f.tree('Connections').kids:
 if c.name=='C'and len(c.props)>=3 and isinstance(c.props[1],int)and isinstance(c.props[2],int):ch[c.props[2]].append(c.props[1])
mid=next(i for i,m in o.items()if m.name=='Model'and text(m.props[1])=='Skirt');ge=next(o[i]for i in ch[mid]if i in o and o[i].name=='Geometry')
uv=ge.first('LayerElementUV');Q=uv.value('UV').reshape(-1,2)[uv.value('UVIndex')];of=np.r_[0,np.cumsum([len(f)for f in s['F']])]
# Actual UV seams / native topology, including triangles.
from scipy.sparse.csgraph import connected_components
from scipy.sparse import coo_matrix
edges=collections.defaultdict(list)
for i,v in enumerate(s['F']):
 u=Q[of[i]:of[i+1]]
 for j,k in enumerate(np.roll(np.arange(len(v)),-1)):
  x,y=int(v[j]),int(v[k]);a,b=tuple(np.round(u[j],8)),tuple(np.round(u[k],8))
  if x>y:x,y=y,x;a,b=b,a
  edges[(x,y,a,b)].append(i)
pairs=[]
for e,z in edges.items():
 if len(z)==2:pairs.extend((z,z[::-1]))
nw=coo_matrix((np.ones(len(pairs)),np.array(pairs).T),shape=(len(s['F']),len(s['F']))).tocsr();n,lab=connected_components(nw)
info=[]
for j in sorted(range(n),key=lambda j:-(lab==j).sum()):
 ids=np.flatnonzero(lab==j);ix=np.unique(np.concatenate([s['F'][i]for i in ids]));tri=sum(len(s['F'][i])-2 for i in ids);pp=g[ix];u=np.vstack([Q[of[i]:of[i+1]]for i in ids]);info.append({'lab':int(j),'polys':len(ids),'T':tri,'V':len(ix),'P_bounds_m':np.stack((pp.min(0),pp.max(0))).tolist(),'UV_bounds':np.stack((u.min(0),u.max(0))).tolist()});print(info[-1])
fig,axes=plt.subplots(1,4,figsize=(15,5),layout='constrained')
for ax,axis in zip(axes[:3],[(0,1),(2,1),(0,2)]):
 xy=g[:,list(axis)]*1000
 for j in range(n):
  q=[xy[s['F'][i]]for i in np.flatnonzero(lab==j)];ax.add_collection(PolyCollection(q,facecolors=plt.cm.tab20(j%20),edgecolors='#424242',linewidths=.28,alpha=.65))
 ax.autoscale();ax.set_aspect('equal');ax.set_title(str(axis))
for j in range(n):axes[3].add_collection(PolyCollection([Q[of[i]:of[i+1]]for i in np.flatnonzero(lab==j)],facecolors=plt.cm.tab20(j%20),edgecolors='#424242',linewidths=.25,alpha=.65))
axes[3].autoscale();axes[3].set_aspect('equal');axes[3].set_title('Actual native UV islands')
fig.suptitle('Actual CC0 Sick original skirt, native mesh and material chart qualification')
fig.savefig(D/'actual-skirt-qualification.png',dpi=145)
# native positive weight support, geometric boundary loops.
weights={}
for n,i,w in s['skin']:
 if np.count_nonzero(w>0):weights[n]={'active_rows':int((w>0).sum()),'sum':float(w.sum()),'max':float(w.max()),'min':float(w.min())}
print('weights',weights)
# Original source model has separate body skull/hair etc; body actual pose rig match by bone names and additional garment joints.
print('source skirt bounds',g.min(0),g.max(0))
q={'source_cloth_sha256':hashlib.sha256(src['Cloth.fbx']).hexdigest(),'source_body_sha256':hashlib.sha256(src['Sick.fbx']).hexdigest(),'V':len(g),'T':len(F),'native_chart_uv_islands':info,'skin':weights}
(D/'source-skirt-qualification.json').write_text(json.dumps(q,indent=2)+'\n')
np.savez_compressed(D/'private-skirt-uv.npz',P=g,tri=F,face_index=np.concatenate(s['F']),face_offsets=of,UV=Q,labels=lab)
