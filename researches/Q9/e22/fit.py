"""Observed-only equal-basis patch fits: uniform point vs weighted seam objective."""
from pathlib import Path
import os,sys,json,hashlib,time,collections,math
import numpy as np
H=Path(__file__).resolve().parent;E=Path(os.environ.get('ANIMAKE_RENDER_HELPERS',H.parent/'animake-q3e11-visible-parts-62'/'frozen'));sys.path.insert(0,str(E))
from strict_crossing_gate import exact
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
D=H/'observed';O=H/'fit';assert not O.exists();O.mkdir()
cam=json.loads((D/'camera.json').read_text());marks=json.loads((D/'marks.json').read_text());assert marks['source_geometry_not_provided']and marks['shared_seam_row_labels']==[6,7];assert sha(D/'train-mask.npz')==cam['train_mask_sha256']
C=cam['train_cameras'];N=512;span=cam['picture_span_m'];markrows=[];pts={}
for p in marks['marks']:
 views=p['views'];A=[];b=[];directions=[]
 for v in views:
  k=v['view'];x,y=v['pixel_xy_center'];ax=np.asarray(C[k]['axes_right_up_back']);A.extend([ax[0],-ax[1]]);b.extend([(x-N/2)/N,(y-N/2)/N]);directions.append(ax[2])
 directions=np.asarray(directions);nonparallel=bool(len(views)>=2 and np.min(np.abs(directions@directions.T))<=np.cos(np.deg2rad(30))+1e-12)
 r={'row':p['row'],'col':p['col'],'observation_count':len(views),'view_axes_nonparallel':nonparallel}
 if len(A)>=4:
  a=np.asarray(A);b=np.asarray(b);q,_,rank,s=np.linalg.lstsq(a,b,rcond=1e-12);respx=np.linalg.norm(((a@q-b)*N).reshape(-1,2),axis=1);cond=float(s[0]/s[-1])if s[-1]>0 else None
  r.update(triangulation_rank=int(rank),triangulation_condition=cond,reprojection_RMS_px=float(np.sqrt(np.mean(respx**2))),reprojection_max_px=float(respx.max()),triangulated_normalized_point=q.tolist())
  good=bool(nonparallel and rank==3 and cond is not None and cond<=20 and r['reprojection_RMS_px']<=1.5 and r['reprojection_max_px']<=2.5)
 else:good=False
 r['qualified']=good;markrows.append(r)
 if good:pts[(p['row'],p['col'])]=q
patch=[k for k in pts if k[0]<=6];seam=[c for c in(0,1,3,5,6)if (6,c)in pts and(7,c)in pts]
def bern(t):return np.stack([math.comb(3,i)*t**i*(1-t)**(3-i)for i in range(4)],axis=1)
def matrix(uv):
 uv=np.asarray(uv).reshape(-1,2);uu,vv=uv.T;U=bern(uu);V=bern(vv);return np.einsum('ni,nj->nij',U,V).reshape(-1,16)
P=np.array([pts[k]for k in patch]);UV=np.array([[c/6,r/6]for r,c in patch]);X=matrix(UV)
S=matrix([[c/6,1]for c in seam]);Dlt=S-matrix([[c/6,5/6]for c in seam]);targets=np.array([pts[(7,c)]-pts[(6,c)]for c in seam])
weights=np.array([4 if r==6 else 1 for r,c in patch],float)
data={'A':(X,P),'B':(np.vstack([X*np.sqrt(weights[:,None]),np.sqrt(2)*Dlt]),np.vstack([P*np.sqrt(weights[:,None]),np.sqrt(2)*targets]))}
models={};gates={'minimum_patch_mark_count':len(patch)>=20,'minimum_seam_pair_count':len(seam)>=4}
for k,(x,y)in data.items():
 raw=np.linalg.svd(x,compute_uv=False);sc=np.linalg.norm(x,axis=0)
 if len(raw)<16 or np.min(sc)<=0:rank=0;cond=None
 else:
  s=np.linalg.svd(x/sc,compute_uv=False);rank=int(np.linalg.matrix_rank(x/sc,tol=s[0]*1e-12));cond=float(s[0]/s[-1])if s[-1]>0 else None
 models[k]={'rank':rank,'condition_equilibrated':cond,'raw_condition':float(raw[0]/raw[-1])if len(raw)>0 and raw[-1]>0 else None};gates[k+'_rank_and_condition']=rank==16 and cond is not None and cond<=1e4
admission={'schema':'Q9-e22-observed-seam-admission','planned_patch_marks':25,'planned_external_marks':5,'qualified_patch_marks':len(patch),'qualified_external_marks':sum(k[0]==7 for k in pts),'qualified_seam_pair_cols':seam,'all_mark_receipts':markrows,'design':models,'gates':gates,'qualified':all(gates.values()),'marks_sha256':sha(D/'marks.json'),'camera_sha256':sha(D/'camera.json'),'no_native_geometry_read':True}
(O/'observation-admission.json').write_text(json.dumps(admission,indent=2,sort_keys=True,allow_nan=False)+'\n');print('admission',admission['qualified'],len(patch),'seam pairs',len(seam),models,flush=True)
if not admission['qualified']:
 (O/'fit-index.json').write_text(json.dumps({'status':'abstained','reason':'shared observed seam/point or rank qualification failure','admission_sha256':sha(O/'observation-admission.json')},indent=2,sort_keys=True)+'\n');sys.exit(0)
np.savez_compressed(O/'observed-only-triangulation.npz',patch_points=P,patch_uv=UV,seam_column_ids=np.asarray(seam),observed_external_increments=targets)
alluv=np.array([[c/6,r/6]for r in range(7)for c in range(7)],float)
F=[]
for r in range(6):
 for c in range(6):
  a=r*7+c;b=a+1;d=a+8;e=a+7;F.extend([(a,e,d),(a,d,b)])
F=np.asarray(F,np.int32);assert len(F)==72
def topo(v,F):
 a=v[F];area=np.linalg.norm(np.cross(a[:,1]-a[:,0],a[:,2]-a[:,0]),axis=1)/2;e=collections.Counter(tuple(sorted((int(a),int(b))))for t in F for a,b in zip(t,np.roll(t,-1)));b=np.asarray([p for p,n in e.items()if n==1]);deg=collections.Counter(b.ravel());u=list(range(len(v)))
 def root(i):
  while i!=u[i]:u[i]=u[u[i]];i=u[i]
  return i
 for i,j in b:u[root(i)]=root(j)
 cycles=len({root(i)for i in deg})if all(n==2 for n in deg.values())else None
 return {'vertices':len(v),'triangles':len(F),'distinct_vertices':len(np.unique(np.round(v,10),axis=0)),'boundary_edges':len(b),'boundary_cycles':cycles,'nonmanifold_edges':sum(n>2 for n in e.values()),'Euler':len(v)-len(e)+len(F),'degenerate_triangles':int(np.sum(area<=1e-12)),'strict_nonadjacent_crossings':len(exact(v,F,np.ones(len(F),bool))),'finiteness':bool(np.isfinite(v).all())}
out={'schema':'Q9-e22-seam-objective-fits','status':'fit','admission_sha256':sha(O/'observation-admission.json'),'actual_observed_input_sha256':sha(O/'observed-only-triangulation.npz'),'actual_no_native_geometry_read':True,'same_72T_16_coefficient_geometry':True,'arms':{}}
for kind,(x,y)in data.items():
 st=time.perf_counter();sc=np.linalg.norm(x,axis=0);Q0,_,rank,s=np.linalg.lstsq(x/sc,y,rcond=1e-12);Q=Q0/sc[:,None];v=matrix(alluv)@Q;wall=time.perf_counter()-st;assert rank==16
 pts_err=np.linalg.norm(X@Q-P,axis=1);sd=np.linalg.norm(S@Q-np.array([pts[(6,c)]for c in seam]),axis=1);der=np.linalg.norm(Dlt@Q-targets,axis=1);qa=topo(v,F);good=qa['finiteness']and qa['distinct_vertices']==49 and qa['Euler']==1 and qa['boundary_cycles']==1 and qa['degenerate_triangles']==0 and qa['nonmanifold_edges']==0 and qa['strict_nonadjacent_crossings']==0
 f=O/kind;f.mkdir();np.save(f/'coefficients.npy',Q,allow_pickle=False);np.savez_compressed(f/'mesh.npz',vertices=v,faces=F)
 out['arms'][kind]={'basis':'same cubic Bernstein tensor','objective':'uniform observed point residual'if kind=='A'else'point+weighted seam-position4+derivative2 bundle','coefficients_vectors':16,'coefficient_sha256':sha(f/'coefficients.npy'),'mesh_sha256':sha(f/'mesh.npz'),'observed_LS_solves':1,'observed_fit_rank':int(rank),'shared_unweighted_patch_RMS_mm':float(np.sqrt(np.mean(pts_err**2))*span*1000),'observed_seam_position_RMS_mm':float(np.sqrt(np.mean(sd**2))*span*1000),'observed_seam_finite_increment_RMS_mm':float(np.sqrt(np.mean(der**2))*span*1000),'actual_fit_wall_seconds':wall,'topology':qa,'valid':bool(good)}
 print(kind,out['arms'][kind],flush=True)
(O/'fit-index.json').write_text(json.dumps(out,indent=2,sort_keys=True,allow_nan=False)+'\n')
