from pathlib import Path
import os
import sys,json
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
R=Path(os.environ['ANIMAKE_REPO']).resolve();sys.path.insert(0,str(R/'base/qa'))
from render_views import Camera,raster
d=np.load('private-native.npz');q=json.load(open('private-training-qual.json'));cfg=q['camera'];C=cfg['center_m'];SPAN=cfg['span_m'];S=cfg['S'];P=d['p19_1'];F=d['f19_1']
base={f'm{k}':(d[f'p{k}'],d[f'f{k}'])for k in [0,1,7,8,20,22,23,24,25,26,27,29,30]};other={f'h{i}':(d[f'p19_{i}'],d[f'f19_{i}'])for i in range(2,9)};brows={f'b{i}':(d[f'p28_{i}'],d[f'f28_{i}'])for i in (1,2)}
def combined(cam,models):
 v=[];f=[];o=[];start=0;off=0;ranges={}
 for i,(k,(p,g))in enumerate(models.items()):v.append(p);f.append(g+off);o.extend([i]*len(g));ranges[k]=(start,start+len(g));off+=len(p);start+=len(g)
 h,_,n=raster(cam(np.vstack(v)),np.vstack(f),cam.size,False)
 return h,n,ranges
seed=set();logs=[]
for yaw in [180,135,90]:
 cam=Camera(C,SPAN,yaw,0,size=(S,S));h0,_,r0=combined(cam,{**base,**other,**brows});h,_,r=combined(cam,{**base,**other,**brows,'target':(P,F)});b0=(h0>=r0['b2'][0])&(h0<r0['b2'][1]);block=b0&(h>=r['target'][0])&(h<r['target'][1]);ids=np.unique(h[block]-r['target'][0]);seed.update(ids.tolist());logs.append({'yaw':yaw,'actual_source_target_blocked_brow_px':int(block.sum()),'seed_triangle_count':len(ids)})
print('seeds',len(seed),logs)
# fixed face expansion by vertex adjacency graph, 2 rings then choose actual patch.
selected=set(seed)
for _ in range(2):
 v=np.unique(F[list(selected)]);selected.update(np.flatnonzero(np.isin(F,v).any(1)).tolist())
tids=np.array(sorted(selected));U=np.unique(F[tids]);outside=np.ones(len(F),bool);outside[tids]=False;boundary=np.intersect1d(U,np.unique(F[outside]));free=np.setdiff1d(U,boundary);f=np.searchsorted(U,F[tids]);es=np.vstack([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]]);nc,l=connected_components(coo_matrix((np.ones(len(es)),tuple(es.T)),shape=(len(U),len(U))).tocsr(),directed=False)
print('patch',len(tids),len(U),len(boundary),len(free),'components',nc,'free per comp',[int(np.isin(U[l==i],free).sum())for i in range(nc)])
print('bounds source',P[U].min(0)*1000,P[U].max(0)*1000)
q={'seed_faces':len(seed),'faces':len(tids),'vertices':len(U),'boundary_vertices':len(boundary),'free_vertices':len(free),'components':nc,'free_per_component':[int(np.isin(U[l==i],free).sum())for i in range(nc)],'train_source_brow_blockers':logs}
Path('private-patch-scope.json').write_text(json.dumps(q,indent=2));np.savez_compressed('private-patch-selection.npz',face_ids=tids,vertices=U,boundary_ids=boundary,free_ids=free,patch_local_faces=f)
