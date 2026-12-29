from pathlib import Path
import os
import sys,json
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
R=Path(os.environ['ANIMAKE_REPO']).resolve();sys.path.insert(0,str(R/'base/qa'));from posed_glb import PosedGLB
p=Path(os.environ['ANIMAKE_AKANE_VRM']).resolve();m=PosedGLB(p);d=np.load('private-native-hair.npz');P=d['P'];F=d['F'];rawL=d['raw_label'];original=d['original_P'];W=d['denseW'];names=d['joint_names'].tolist();world=m.world();roots=m.doc['extensions']['VRM']['secondaryAnimation']['boneGroups'][0]['bones'];children={i:m.nodes[i].get('children',[])for i in range(len(m.nodes))}
def desc(i):
 z={i}
 for j in children[i]:z|=desc(j)
 return z
v,ix,rev=np.unique(original,axis=0,return_index=True,return_inverse=True);V=P[ix];g=rev[F];edge=np.unique(np.sort(np.vstack([g[:,[0,1]],g[:,[1,2]],g[:,[2,0]]]),axis=1),axis=0);w=np.linalg.norm(V[edge[:,0]]-V[edge[:,1]],axis=1);graph=coo_matrix((np.r_[w,w],(np.r_[edge[:,0],edge[:,1]],np.r_[edge[:,1],edge[:,0]])),shape=(len(V),len(V))).tocsr()
roots_ids=np.zeros(len(P),bool);tips=np.zeros(len(P),bool);rows=[]
for i in np.unique(rawL):
 u=np.where(rawL==i)[0];anchors=[];rootlabels=[];closest=[]
 for k in roots:
  dn=[names.index(m.nodes[x].get('name'))for x in desc(k) if m.nodes[x].get('name') in names];w0=W[u][:,dn].sum(1);c=world[k][:3,3];dist=np.linalg.norm(P[u]-c,axis=1);sup=(w0>=.2);sel=u[sup&(dist<=.018)]
  if sup.any():closest.append((m.nodes[k]['name'],round(float(dist[sup].min()*1000),2),int(sup.sum()),len(np.unique(rev[sel]))))
  if len(np.unique(rev[sel]))>=3:anchors.extend(sel.tolist());rootlabels.append(m.nodes[k]['name'])
 if anchors:
  ar=np.unique(rev[anchors]);roots_ids[np.isin(rev,ar)]=True;dd=dijkstra(graph,directed=False,indices=ar,min_only=True);v0=np.unique(rev[u]);D=dd[v0];assert np.isfinite(D).all()
  # Tip candidate is distal source geodesic compared to verified actual native root support; no semantic claim for fused shape.
  M=D.max();t0=v0[D>=.95*M];tips[np.isin(rev,t0)]=True
  rows.append({'physical_mass':int(i),'native_root_names':rootlabels,'root_vertices':len(ar),'tip_vertices':len(t0),'max_geodesic_mm':float(M*1000),'nearest_weighted_native_roots':closest})
 else:rows.append({'physical_mass':int(i),'native_root_names':[],'root_vertices':0,'tip_vertices':0,'max_geodesic_mm':None,'nearest_weighted_native_roots':closest})
for r in rows:print(r)
print('raw root',roots_ids.sum(),'tip',tips.sum(),'qual masses',sum(bool(r['native_root_names'])for r in rows))
np.savez_compressed('private-anchor-masks.npz',roots=roots_ids,tips=tips)
Path('anchor-qualification.json').write_text(json.dumps({'scope':'Actual native secondaryAnimation bone root hierarchy, true rest bone world gauge, weighted≥.2 and nearest≤18mm verified at least3 physical vertices; tip is distal source geodesic proxy, not semantic visual leaf count.','native_root_count':len(roots),'qualified_physical_masses':sum(bool(r['native_root_names'])for r in rows),'raw_root_count':int(roots_ids.sum()),'raw_tip_count':int(tips.sum()),'rows':rows},indent=2))
