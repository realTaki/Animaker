from pathlib import Path
import os
import sys,json,hashlib
import numpy as np
from scipy.sparse.csgraph import connected_components
from scipy.sparse import coo_matrix
from scipy.linalg import solve
R=Path(os.environ['ANIMAKE_REPO']).resolve();sys.path.insert(0,str(R/'base/qa'))
from render_views import Camera,raster
from strict_crossing_gate import exact,cross_exact
D=Path('.');T=D/'train';T.mkdir(exist_ok=True);sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
d=np.load('private-native.npz');q=json.load(open('private-training-qual.json'));cfg=q['camera'];C=cfg['center_m'];SPAN=cfg['span_m'];S=cfg['S'];P=d['p19_1'];F=d['f19_1'];st=np.load('private-patch-selection.npz');sel=st['face_ids'];U=st['vertices'];b=st['boundary_ids'];free=st['free_ids'];f=st['patch_local_faces'];lf=np.searchsorted(U,free);lb=np.searchsorted(U,b)
base={f'm{k}':(d[f'p{k}'],d[f'f{k}'])for k in [0,1,7,8,20,22,23,24,25,26,27,29,30]};other={f'h{i}':(d[f'p19_{i}'],d[f'f19_{i}'])for i in range(2,9)};brows={f'b{i}':(d[f'p28_{i}'],d[f'f28_{i}'])for i in (1,2)}
ed=np.vstack([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]]);ed=np.vstack([ed,ed[:,::-1]]);A=(coo_matrix((np.ones(len(ed)),tuple(ed.T)),shape=(len(U),len(U))).toarray()>0).astype(float);L=np.diag(A.sum(1))-A;nc,l=connected_components(coo_matrix(A).tocsr(),directed=False)
sc=np.zeros((len(U),3));sc[lb]=P[b];H=L[np.ix_(lf,lf)];W=L[np.ix_(lf,lb)];sc[lf]=solve(H,-W@sc[lb],assume_a='pos')
modes=[]
eig=[]
for i in range(nc):
 rows=np.where((l==i)&np.isin(np.arange(len(l)),lf))[0];E,V=np.linalg.eigh(L[np.ix_(rows,rows)]);assert E[0]>1e-8 and len(rows)>=5
 eig.append(E[:3].tolist())
 for j in range(3):
  v=V[:,j]/max(abs(V[:,j]));v*=np.sign(v[np.argmax(abs(v))]);m=np.zeros(len(U));m[rows]=v;modes.append(m)
modes=np.array(modes).T;assert np.all(modes[lb]==0) and np.isfinite(sc).all();tri=sc[f];a=np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1)*.5
print('harmonic minimum triangle area mm2',a.min()*1e6,'min eig',min(x[0]for x in eig))
assert a.min()>1e-12
# Exact held native truth isolated from fit. Fit gets only seam scaffold and actual render observations.
np.savez_compressed(T/'scaffold.npz',base_points=sc,faces=f,modes=modes,local_free_indices=lf,local_boundary_indices=lb)
fixedmask=np.ones(len(F),bool);fixedmask[sel]=False;fixed={**base,**other,**brows,'fixed_h1':(P,F[fixedmask])}
def combined(cam,models):
 v=[];f=[];start=0;off=0;ranges={}
 for k,(p,g)in models.items():v.append(p);f.append(g+off);ranges[k]=(start,start+len(g));off+=len(p);start+=len(g)
 h,_,n=raster(cam(np.vstack(v)),np.vstack(f),cam.size,False);return h,n,ranges
rows=[]
for yaw in (180,135,90):
 cam=Camera(C,SPAN,yaw,0,size=(S,S));h,nd,r=combined(cam,fixed);B=(h>=r['b2'][0])&(h<r['b2'][1]);hit,_,dep=raster(cam(P[U]),f,cam.size,False);iso=hit>=0;vis=iso&(dep>nd);truth=B&~vis;np.savez_compressed(T/f'view-{yaw}.npz',fixed_depth=nd,fixed_brow=B,source_patch_isolated=iso,source_patch_visible=vis,source_visible_brow=truth);rows.append({'yaw':yaw,'patch_isolated_px':int(iso.sum()),'patch_visible_px':int(vis.sum()),'fixed_potential_brow_px':int(B.sum()),'source_visible_brow_px':int(truth.sum()),'source_hidden_brow_px':int((B&vis).sum())})
 # confirm exact full source original render equals split scene on brow (tie-free).
 h0,_,r0=combined(cam,{**base,**other,**brows,'h1':(P,F)});full=(h0>=r0['b2'][0])&(h0<r0['b2'][1]);assert np.array_equal(truth,full),(yaw,(truth!=full).sum())
# Source context reference for actual geometric contacts (never fit).
chosen=~fixedmask;src_self=exact(P,F,chosen);ctx={}
for k,(v,g)in {**base,**other,**brows}.items():
 z=cross_exact(P,F,v,g,selected_a=chosen)
 if len(z):ctx[k]=z.tolist()
private={'actual_source_patch_intrashell_pairs':src_self.tolist(),'actual_source_external_context_pairs':ctx}
Path('private-physical-baseline.json').write_text(json.dumps(private,indent=2))
receipt={'camera':cfg,'source_observed_views':rows,'scaffold':{'triangles':len(f),'vertices':len(U),'free':len(lf),'boundary':len(lb),'components':nc,'mode_count':len(eig)*3,'free_scalar_dofs':len(eig)*9,'small_eigenvalues':eig,'harmonic_min_area_mm2':float(a.min()*1e6),'input_true_interior_vertex_count':0},'files':{p.name:sha(p)for p in sorted(T.glob('*.npz'))}}
(T/'packet.json').write_text(json.dumps(receipt,indent=2))
print('observed',rows,'source actual intra patch + fixed pairs',len(src_self),'source context',[(k,len(v))for k,v in ctx.items()])
