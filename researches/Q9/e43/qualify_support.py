"""Geometry-only owner seed support, original source rig and exact cuff. Does not calculate candidate W."""
from pathlib import Path
import sys,json,hashlib
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components,dijkstra
C=Path('${ANIMAKE_HISTORICAL_REPO_ROOT}');sys.path.insert(0,str(C/'base/qa'))
from posed_glb import PosedGLB
D=Path(__file__).resolve().parent;m=PosedGLB(C/'dist/pilot/anime-pilot-quad.glb');s=np.load(D/'private-source-geometry.npz');P=s['P'];I=s['I'];rim=s['rim'];wr=s['wrist'];digit=s['segments'];labs=s['source_segment_labels'].tolist()
skin=m.doc['skins'][m.nodes[190]['skin']];by={m.nodes[k]['name']:i for i,k in enumerate(skin['joints'])};ib=m.array(skin['inverseBindMatrices']).reshape(-1,4,4).transpose(0,2,1);bind=np.linalg.inv(ib);elbow=bind[by['lowerarm_r'],:3,3]
# Original anatomical palm axis fan, one hand owner, and original elbow-to-wrist axis.
axes=np.r_[digit,np.array([[wr,a]for a in digit[::3,0]]),np.array([[elbow,wr]])];grp=np.r_[np.arange(15),np.full(5,15),16];names=labs+['hand_r','lowerarm_r'];u=axes[:,1]-axes[:,0];v=P[:,None,:]-axes[None,:,0,:];t=np.einsum('vjc,jc->vj',v,u)/np.sum(u*u,axis=1);di=np.linalg.norm(v-np.clip(t,0,1)[:,:,None]*u,axis=2)
dot=np.arange(len(P));gs=np.array([np.min(di[:,grp==k],axis=1)for k in range(17)]).T
closest=np.argmin(gs,axis=1)
geom_group=np.r_[np.repeat(np.arange(5),3),5,6]
ang=np.linalg.norm((P[None]-axes[:,0,None]),axis=2) # read only; not required for weighting
# Use actual interior points of axial bone segments and winner classes; forearm actual cuff
# lies well above full elbow, so trim only to 5%-98% actual segment support.
# Qualification is not a fit, and support uses no original interior weight.
seeds={}
for k,name in enumerate(names):
 ids=np.flatnonzero(grp==k);i=ids[np.argmin(di[:,ids],axis=1)];q=t[dot,i]
 competitor=np.min(gs[:,geom_group!=geom_group[k]],axis=1)
 margin=gs[:,k]/np.maximum(competitor,1e-12)
 range_ok=(q>=.2)&(q<=.8) if k<16 else(q>=.05)&(q<=.98)
 ok=(closest==k)&range_ok&(margin<=.8)&(~np.isin(dot,rim))
 seeds[k]=np.flatnonzero(ok)
 print(name,len(seeds[k]),float(np.min(gs[ok,k])*1000) if ok.any()else None)
# Need actual connected graph paths; no disconnected source or zero metric edge.
E=np.unique(np.sort(np.vstack([I[:,[0,1]],I[:,[1,2]],I[:,[2,0]]]),axis=1),axis=0);L=np.linalg.norm(P[E[:,0]]-P[E[:,1]],axis=1)
G=coo_matrix((np.r_[L,L],(np.r_[E[:,0],E[:,1]],np.r_[E[:,1],E[:,0]])),shape=(len(P),len(P))).tocsr()
n,lab=connected_components(G,directed=False)
# "Close but geodesically separated" independent geometric risk: native query nearest
# 3D point of a different digit class, compare linked actual surface distance (threshold 4mm Euclidean and 20mm geodesic).
from scipy.spatial import cKDTree
risk=[]
for k in range(5):
 A=np.flatnonzero((closest<15)&(geom_group[closest]==k));B=np.flatnonzero((closest<15)&(geom_group[closest]!=k))
 dd,j=cKDTree(P[B]).query(P[A]);near=np.flatnonzero(dd<=.004)
 for z in near:
  a=int(A[z]);b=int(B[j[z]]);risk.append((a,b,float(dd[z])))
# Deterministic bounded example, actual different-class Euclidean neighbours, not donor W.
risk=sorted(risk,key=lambda x:(x[2],x[0],x[1]))
rows=[]
for a,b,dist in risk[:40]:
 geo=float(dijkstra(G,indices=a,directed=False,limit=.2)[b]);rows.append([dist*1000,geo*1000 if np.isfinite(geo) else None])
source={ 'seed_rule':'nearest owner skeleton segment/fan and axial segment interior, ratio to non-owner anatomical group <=.8, excludes fixed cuff', 'actual_source_seed_counts':{name:len(seeds[k])for k,name in enumerate(names)},'all17_seeded_ge10':all(len(z)>=10 for z in seeds.values()),'graph_connected_count':int(n),'graph_edges':len(E),'edge_length_mm_min_max':[float(L.min()*1000),float(L.max()*1000)],'geometry_only_close_different_digit_queries_le4mm':len(risk),'bounded_smallest40_samples_euclidean_and_geodesic_mm':rows,'n_of_sample_geodesic_min20mm':sum(x[1] is None or x[1]>=20 for x in rows)}
(D/'source-owner-seed-support.json').write_text(json.dumps(source,indent=2)+'\n')
np.savez_compressed(D/'private-source-owner-seeds.npz',axes=axes,axis_groups=grp,names=np.asarray(names),geometry_group=geom_group,source_seed_idx=np.concatenate(list(seeds.values())),source_seed_owner=np.concatenate([np.full(len(v),k)for k,v in seeds.items()]),axis_owner_distance=gs,E=E)
print(json.dumps({k:v for k,v in source.items()if k!='bounded_smallest40_samples_euclidean_and_geodesic_mm'},indent=2))
