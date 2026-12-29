"""Post-only source-relative geometry error localization; no refit, no metric change."""
import numpy as np,collections,json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
D=Path(__file__).resolve().parent
a=np.load(D/'private-native-source.npz');d=np.load(D/'private-chart-fit-input.npz');P=a['Skirt_P'];F=a['Skirt_F'];Q=np.load(D/'private-A.npz')['P'];X=d['chart'];nm=lambda p:np.cross(p[F[:,1]]-p[F[:,0]],p[F[:,2]]-p[F[:,0]])
u=nm(P);v=nm(Q);ar=np.linalg.norm(u,axis=1);br=np.linalg.norm(v,axis=1);n=u/np.maximum(ar[:,None],1e-15);m=v/np.maximum(br[:,None],1e-15);dot=np.sum(n*m,axis=1);bad=dot<0
E=collections.defaultdict(list)
for i,f in enumerate(F):
 for p,q in zip(f,np.roll(f,-1)):E[tuple(sorted((int(p),int(q))))].append(i)
fold=[]
for k,z in E.items():
 if len(z)!=2:continue
 i,j=z;theta=float(np.degrees(np.arccos(np.clip(n[i]@n[j],-1,1))))
 if theta>=45:fold.extend(z)
fold=np.unique(fold);adj=np.zeros(len(F),bool);adj[fold]=True
# Source geometric crease area and location report independent of candidate.
p50=np.percentile(np.linalg.norm(P-Q,axis=1)*1000,[50,95,100]);center=P[F].mean(1);y=center[:,1]*1000
res={'rest_opposite_source_normal_faces':int(bad.sum()),'source_faces_incident_to_geometric_edge_turn_ge45deg':int(adj.sum()),'opposite_with_source_fold_incidence':int((bad&adj).sum()),'opposite_outside_direct_fold_incidence':int((bad&~adj).sum()),'rest_area_ratio_lt025':int((br/ar<.25).sum()),'normal_angle_p95_deg':float(np.percentile(np.degrees(np.arccos(np.clip(dot,-1,1))),95)),'all_vertex_error_mm_p50_p95_max':p50.tolist(),'source_opposite_y_mm_minmax':[float(y[bad].min()),float(y[bad].max())],'band_affected':[{'source_y_mm':[j,j+20],'face_count':int(((y>=j)&(y<j+20)).sum()),'opposite':int((bad&(y>=j)&(y<j+20)).sum())}for j in range(560,860,20)],'largest_source_relative_turn':[{ 'face_id':int(i),'dot':float(dot[i]),'area_ratio':float(br[i]/ar[i]),'source_centroid_mm':(center[i]*1000).tolist()}for i in np.argsort(dot)[:12]]}
(D/'failure-diagnosis.json').write_text(json.dumps(res,indent=2)+'\n')
fig,axes=plt.subplots(2,3,figsize=(12,7.4),layout='constrained')
for k,axes2 in enumerate(axes):
 for i,axis in enumerate([(0,1),(2,1),(0,2)]):
  p=P if k==0 else Q;ax=axes2[i];color=np.full((len(F),4),[.63,.72,.80,.80]);color[bad]=[.93,.25,.36,.92];ax.add_collection(PolyCollection(p[F][:,:,axis]*1000,facecolors=color,edgecolors='#313a43',linewidths=.18));ax.autoscale();ax.set_aspect('equal');ax.set_title(('Actual source'if k==0 else 'A=B matched fit')+' '+['front','side','top'][i])
fig.suptitle(f'Actual source-relative normal failures (rest): {bad.sum()} faces >90°; red marks same physical face IDs, not new collisions')
fig.savefig(D/'actual-fold-failure.png',dpi=155);print(json.dumps(res,indent=2))
