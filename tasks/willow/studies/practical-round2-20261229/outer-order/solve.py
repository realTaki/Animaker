"""One preregistered two-section local rearward ordering solution on native S."""
from pathlib import Path
import argparse,sys,time,json,hashlib,copy,struct
from collections import Counter
import numpy as np
from scipy.optimize import minimize
D=Path(__file__).resolve().parent.parent;sys.path.insert(0,str(D/'frozen-kit/base/qa'));sys.path.insert(0,str(D/'run/v5-witness-code'))
from posed_glb import PosedGLB,join
from render_views import Camera
from crossing_witness_visibility import OpaqueOrthographicView
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
for line in (D/'outer-order/prereg.sha256').read_text().splitlines():h,p=line.split('  ',1);assert sha(D/p)==h,p
plan=json.load(open(D/'outer-order/plan.json'));src=D/'tip/willow-v7b.glb';assert sha(src)==plan['v7b_sha256']and sha(D/'sleeve/willow-v6b.glb')==plan['v6b_sha256']
ctP=Path(__import__('os').path.expandvars('${ANIMAKE_WILLOW_CURVE_WORK}/handoff/control-table.json'));assert sha(ctP)==plan['source_curve_table_sha256'];ct=json.load(open(ctP))
T0=time.monotonic();m=PosedGLB(src);parts=list(m.parts());P3,F3,owner=join(parts);names=[p.name for p in parts];by={p.name:p for p in parts}
H=plan['conditional_previous_hook'];S=plan['modified_native_neighbor'];hi,si=names.index(H),names.index(S);offset=int(np.searchsorted(owner,si))
meshes=json.load(open(D/'run/new-hair-meshes-v5b.json'));ms=next(x for x in meshes if x['name']=='Body flank | viewer-right outer S');mh=next(x for x in meshes if x['name']=='Cheek curl | viewer-right flared hook')
s=np.asarray(ms['railStations']);t=np.asarray(mh['railStations']);assert np.array_equal(s[[4,5,6]],plan['allowed_S_station_t'])
h=by[H].points[:len(t)*8].reshape(-1,8,3);q=h[:,2].copy();q[-1]=(h[-1,0]+h[-1,4])/2
tt=np.linspace(.69,1,81);guide=np.stack([np.interp(tt,t,q[:,i])for i in range(3)],axis=-1)
station_vertex=np.r_[np.repeat(np.arange(len(s)),8),0,len(s)-1]
c=ct['cameras']['239'];cam=Camera(c['target_m'],c['picture_height_m'],c['yaw_deg'],c['pitch_deg'],size=(c['pixels'][1],c['pixels'][0]))
assert c['yaw_deg']==c['pitch_deg']==0
# Both sides: full physical support, independent of front/back material culling.
r=OpaqueOrthographicView(P3,F3,owner,cam,np.zeros(len(F3),bool),cover_margin_m=.00025)
A=[];gaps=[];rows=[];supportH=0;supportBoth=0
for j,x in enumerate(cam(guide)):
 key=tuple(np.floor(x[:2]/r.tile).astype(int));ids=r.bins.get(key,np.empty(0,int))
 if not len(ids):continue
 bary=r.bary(ids,x);mask=(bary>=-1e-8).all(1)&(r.min[ids]<=x[:2]+1e-8).all(1)&(r.max[ids]>=x[:2]-1e-8).all(1)
 ids=ids[mask];bary=bary[mask];z=np.einsum('ij,ij->i',bary,r.tr[ids,:,2])
 kh=owner[ids]==hi
 if not kh.any():continue
 supportH+=1;hs=float(z[kh].min())
 ks=owner[ids]==si
 if not ks.any():continue
 supportBoth+=1
 for k in np.flatnonzero(ks):
  face=int(ids[k]-offset);verts=by[S].triangles[face];a=station_vertex[verts];b=bary[k]
  w=np.array([sum(b[np.isin(a,[4,5])]),sum(b[a==6])])
  gap=float((z[k]-hs+.0005)*1000)
  assert w.min()>-1e-7 and w.sum()<1.0000001
  A.append(w);gaps.append(gap);rows.append(dict(hook_sample=j,hook_t=float(tt[j]),source_x_y_px=x[:2].tolist(),native_hook_rear_mm=hs*1000,native_S_ray_depth_mm=float(z[k]*1000),necessary_posterior_mm=gap,S_face=face,S_station_indices=a.tolist(),row_weights=w.tolist()))
A=np.asarray(A,float);G=np.asarray(gaps,float)
assert len(A)>0 and supportH>=75
def f(d):return float(d@d+.4*(d[0]-d[1])**2)
def df(d):return 2*d+.8*(d[0]-d[1])*np.array([1.,-1.])
ineq=lambda d:np.r_[A@d-G,8-(d[0]-d[1]),8+(d[0]-d[1])]
jac=lambda d:np.r_[A,np.array([[-1,1],[1,-1]],float)]
res=minimize(f,np.array([28.,28.]),jac=df,bounds=[(0,32),(0,32)],constraints=[{'type':'ineq','fun':ineq,'jac':jac}],method='SLSQP',options={'ftol':1e-10,'maxiter':200})
x=res.x;minMargin=float(ineq(x).min())
proof={'candidate':'v8','feasible':bool(res.success and minMargin>=-1e-5),'solverStatus':int(res.status),'solverMessage':str(res.message),'iterations':int(res.nit),'objective':f(x),'posterior_d45_d6_mm':x.tolist(),'min_all_inequality_residual_mm':minMargin,'source_order_samples':81,'actual_hook_ray_supported':supportH,'actual_S_and_H_supported':supportBoth,'actual_full_shell_S_inequality_count':len(A),'largest_required_gap_mm':float(G.max()),'largest_unaffected_required_positive_mm':float(np.max(np.where(A.sum(1)<1e-10,G,-np.inf)))if np.any(A.sum(1)<1e-10)else None,'private_ray_constraints':rows}
(D/'outer-order/solve-result-private.json').write_text(json.dumps(proof,indent=2))
print(json.dumps({k:v for k,v in proof.items()if k!='private_ray_constraints'},indent=2),flush=True)
if not proof['feasible']:raise SystemExit(2)
# Native one part P/N append. Both material sides, primary XY exact.
doc=copy.deepcopy(m.doc);blob=bytearray(m.file.bin)
ni,k,p=next((ni,k,p)for ni,k,n,p in m.surfaces()if n==S);P=m.array(p['attributes']['POSITION']);N=m.array(p['attributes']['NORMAL']);F=m.triangles(S,p)
assert np.array_equal(P,np.asarray(ms['positions'],dtype='f4').astype(float))
assert P.shape==(274,3)
dz=np.zeros(len(P));dz[np.isin(station_vertex,[4,5])]=-x[0]/1000;dz[station_vertex==6]=-x[1]/1000
Q=P.copy();Q[:,2]+=dz;changed=dz!=0
assert np.array_equal(P[:,:2],Q[:,:2]) and np.array_equal(P[~changed],Q[~changed])
ring0=P[:len(s)*8].reshape(-1,8,3);ring1=Q[:len(s)*8].reshape(-1,8,3)
assert np.max(np.abs((ring0-ring0[:,0:1])-(ring1-ring1[:,0:1])))<1e-14
def geo(X):
 tri=X[F];a=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);assert np.linalg.norm(a,axis=1).min()>1e-12
 g=np.zeros_like(X)
 for j in range(3):np.add.at(g,F[:,j],a)
 return g/np.linalg.norm(g,axis=1,keepdims=True)
n0,n1=geo(P),geo(Q);NN=N+n1-n0;NN/=np.linalg.norm(NN,axis=1,keepdims=True);NN[~changed]=N[~changed]
def append(d,k,i):
 a=np.ascontiguousarray(d.astype('<f4'));r=a.tobytes();off=len(blob);blob.extend(r);blob.extend(b'\0'*(-len(blob)%4))
 vi=len(doc['bufferViews']);doc['bufferViews'].append(dict(buffer=0,byteOffset=off,byteLength=len(r),target=34962));a0=copy.deepcopy(doc['accessors'][i]);a0.pop('byteOffset',None);a0['bufferView']=vi
 if 'min'in a0 or k=='POSITION':a0['min']=a.min(0).tolist()
 if 'max'in a0 or k=='POSITION':a0['max']=a.max(0).tolist()
 idx=len(doc['accessors']);doc['accessors'].append(a0);return idx
new=doc['meshes'][doc['nodes'][ni]['mesh']]['primitives'][k];new['attributes']['POSITION']=append(Q,'POSITION',p['attributes']['POSITION']);new['attributes']['NORMAL']=append(NN,'NORMAL',p['attributes']['NORMAL'])
doc['buffers'][0]['byteLength']=len(blob);a=json.dumps(doc,separators=(',',':'),ensure_ascii=False).encode();a+=b' '*(-len(a)%4);b=bytes(blob);out=D/'outer-order/willow-v8.glb';out.write_bytes(struct.pack('<4sII',b'glTF',2,12+8+len(a)+8+len(b))+struct.pack('<I4s',len(a),b'JSON')+a+struct.pack('<I4s',len(b),b'BIN\0')+b)
summary={k:v for k,v in proof.items()if k!='private_ray_constraints'}
summary.update({'sha256':sha(out),'prior_sha256':sha(src),'changed_S_vertices':int(changed.sum()),'exact_S_fixed_vertices':int((~changed).sum()),'exact_all_S_primary_XY':True,'exact_ring_vectors':True,'S_triangles':len(F),'elapsed_seconds':time.monotonic()-T0})
(D/'outer-order/solve-result.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
