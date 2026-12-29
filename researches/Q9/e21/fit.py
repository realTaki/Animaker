"""Observed-only paired linear fits; no private source geometry imported."""
from pathlib import Path
import os,sys,json,hashlib,time,collections,math
import numpy as np
H=Path(__file__).resolve().parent;E=Path(os.environ.get('ANIMAKE_RENDER_HELPERS',H.parent/'animake-q3e11-visible-parts-62'/'frozen'));sys.path.insert(0,str(E))
from render_views import raster
from strict_crossing_gate import exact
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
D=H/'observed';O=H/'fit';assert not O.exists();O.mkdir()
cam=json.loads((D/'camera.json').read_text());marks=json.loads((D/'marks.json').read_text());assert marks['source_geometry_not_provided']and marks['shared_crease_row_labels']==[3,4];assert sha(D/'train-mask.npz')==cam['train_mask_sha256']
C=cam['train_cameras'];N=512;target=np.load(D/'train-mask.npz',allow_pickle=False)['masks'];span=cam['picture_span_m']
markrows=[];Apoints=[];UV=[];indices=[]
for p in marks['marks']:
 views=p['views'];A=[];b=[];directions=[]
 for v in views:
  k=v['view'];x,y=v['pixel_xy_center'];ax=np.asarray(C[k]['axes_right_up_back']);A.extend([ax[0],-ax[1]]);b.extend([(x-N/2)/N,(y-N/2)/N]);directions.append(ax[2])
 directions=np.asarray(directions);nonparallel=bool(len(views)>=2 and np.min(np.abs(directions@directions.T))<=np.cos(np.deg2rad(30))+1e-12)
 r={'row':p['row'],'col':p['col'],'observation_count':len(views),'view_axes_nonparallel':nonparallel}
 if len(A)>=4:
  a=np.asarray(A);b=np.asarray(b);q,res,rank,s=np.linalg.lstsq(a,b,rcond=1e-12);respx=(a@q-b)*N;cond=float(s[0]/s[-1])if s[-1]>0 else None
  # Pixel error per observation in the two-dimensional camera plane.
  pix=np.linalg.norm(respx.reshape(-1,2),axis=1);r.update(triangulation_rank=int(rank),triangulation_condition=cond,reprojection_RMS_px=float(np.sqrt(np.mean(pix**2))),reprojection_max_px=float(pix.max()),triangulated_normalized_point=q.tolist())
  valid=bool(nonparallel and rank==3 and cond is not None and cond<=20 and r['reprojection_RMS_px']<=1.5 and r['reprojection_max_px']<=2.5)
 else:valid=False
 r['qualified']=valid;markrows.append(r)
 if valid:
  Apoints.append(q);UV.append([p['col']/18,p['row']/7]);indices.append(p['row']*19+p['col'])
P=np.asarray(Apoints);UV=np.asarray(UV)
def bern(t,n):
 return np.stack([math.comb(n,i)*t**i*(1-t)**(n-i)for i in range(n+1)],axis=1)
def matrix(uv,kind):
 u,v=uv.T;U=bern(u,5)
 if kind=='A':W=bern(v,5)
 else:W=np.stack([np.ones(len(v)),v,v*v,v**3,np.maximum(0,v-3/7),np.maximum(0,v-4/7)],axis=1)
 return np.einsum('ni,nj->nij',U,W).reshape(-1,36)
models={};gates={'minimum_mark_count':len(P)>=48}
if len(P):
 for kind in ('A','B'):
  X=matrix(UV,kind);raw=np.linalg.svd(X,compute_uv=False);sc=np.linalg.norm(X,axis=0);assert np.all(sc>0);Z=X/sc;s=np.linalg.svd(Z,compute_uv=False);rk=int(np.linalg.matrix_rank(Z,tol=s[0]*1e-12));cond=float(s[0]/s[-1])if len(s)>=36 and s[-1]>0 else None
  models[kind]={'rank':rk,'condition_equilibrated':cond,'raw_condition':float(raw[0]/raw[-1])if raw[-1]>0 else None,'singular_values_equilibrated':s.tolist(),'column_norms':sc.tolist()};gates[kind+'_full_rank_condition']=rk==36 and cond is not None and cond<=1e4
else:
 for kind in ('A','B'):gates[kind+'_full_rank_condition']=False
admission={'schema':'Q9-e21-observable-grid-admission','planned_marks':60,'qualified_marks':len(P),'mark_details':markrows,'actual_qualified_node_indices':indices,'basis_design':models,'gates':gates,'qualified':all(gates.values()),'marks_sha256':sha(D/'marks.json'),'camera_sha256':sha(D/'camera.json'),'no_native_geometry_read':True}
(O/'observation-admission.json').write_text(json.dumps(admission,indent=2,sort_keys=True,allow_nan=False)+'\n');print('observable admission',admission['qualified'],len(P),'basis',models,flush=True)
if not admission['qualified']:
 (O/'fit-index.json').write_text(json.dumps({'status':'abstained','reason':'shared observed mark or rank qualification failed','admission_sha256':sha(O/'observation-admission.json')},indent=2,sort_keys=True)+'\n');sys.exit(0)
np.savez_compressed(O/'observed-only-triangulation.npz',points=P,uv=UV,node_indices=np.asarray(indices))
alluv=np.array([[c/18,r/7]for r in range(8)for c in range(19)],float)
F=[]
for r in range(7):
 for c in range(18):
  a=r*19+c;b=a+1;d=a+20;e=a+19;F.extend([(a,e,d),(a,d,b)])
F=np.asarray(F,np.int32);assert len(F)==252
def topo(v,F):
 a=v[F];area=np.linalg.norm(np.cross(a[:,1]-a[:,0],a[:,2]-a[:,0]),axis=1)/2;e=collections.Counter(tuple(sorted((int(a),int(b))))for t in F for a,b in zip(t,np.roll(t,-1)))
 b=np.asarray([p for p,n in e.items()if n==1]);deg=collections.Counter(b.ravel());u=list(range(len(v)))
 def root(i):
  while i!=u[i]:u[i]=u[u[i]];i=u[i]
  return i
 for i,j in b:u[root(i)]=root(j)
 cycles=len({root(i)for i in deg})if all(n==2 for n in deg.values())else None
 return {'vertices':len(v),'triangles':len(F),'distinct_vertices':len(np.unique(np.round(v,10),axis=0)),'boundary_edges':len(b),'boundary_cycles':cycles,'nonmanifold_edges':sum(n>2 for n in e.values()),'Euler':len(v)-len(e)+len(F),'degenerate_triangles':int(np.sum(area<=1e-12)),'strict_nonadjacent_crossings':len(exact(v,F,np.ones(len(F),bool))),'finiteness':bool(np.isfinite(v).all())}
def render(v,f,c):
 ax=np.asarray(c['axes_right_up_back']);q=v@ax.T;xyz=np.c_[N/2+N*q[:,0],N/2-N*q[:,1],q[:,2]];hit,_,_=raster(xyz,f,(N,N),one_sided=False);return hit>=0
receipt={'schema':'Q9-e21-paired-representation-fit','status':'fit','admission_sha256':sha(O/'observation-admission.json'),'actual_observation_input_sha256':sha(O/'observed-only-triangulation.npz'),'same_252T_indexed_topology':True,'actual_no_native_geometry_read':True,'arms':{}}
for kind in ('A','B'):
 X=matrix(UV,kind);t=time.perf_counter();scale=np.linalg.norm(X,axis=0);Q0,_,rank,s=np.linalg.lstsq(X/scale,P,rcond=1e-12);Q=Q0/scale[:,None];v=matrix(alluv,kind)@Q;wall=time.perf_counter()-t;assert rank==36
 err=np.linalg.norm(X@Q-P,axis=1);t0=time.perf_counter();mp=np.asarray([render(v,F,c)for c in C]);iou=(mp&target).sum((1,2))/np.maximum(1,(mp|target).sum((1,2)));qa=topo(v,F);qa_time=time.perf_counter()-t0;good=qa['finiteness']and qa['distinct_vertices']==152 and qa['boundary_cycles']==1 and qa['Euler']==1 and qa['nonmanifold_edges']==0 and qa['degenerate_triangles']==0 and qa['strict_nonadjacent_crossings']==0
 dd=O/kind;dd.mkdir();np.save(dd/'coefficients.npy',Q,allow_pickle=False);np.savez_compressed(dd/'mesh.npz',vertices=v,faces=F)
 receipt['arms'][kind]={'basis':'smooth quintic'if kind=='A'else'explicit two-hinge fold','coefficients_vectors':36,'coefficient_sha256':sha(dd/'coefficients.npy'),'mesh_sha256':sha(dd/'mesh.npz'),'observed_LS_solves':1,'observed_fit_rank':int(rank),'observed_fit_RMS_mm':float(np.sqrt(np.mean(err**2))*span*1000),'observed_fit_max_mm':float(err.max()*span*1000),'train_mask_iou_each':iou.tolist(),'train_mask_iou_mean':float(iou.mean()),'topology':qa,'valid':bool(good),'actual_fit_wall_seconds':wall,'actual_train_raster_and_QA_wall_seconds':qa_time}
 print(kind,receipt['arms'][kind],flush=True)
(O/'fit-index.json').write_text(json.dumps(receipt,indent=2,sort_keys=True,allow_nan=False)+'\n')
