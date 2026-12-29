"""Structural actual five-ring eyelid actuation and one bounded linear-constraint solve."""
import sys,json,struct,hashlib,time
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix
from scipy.optimize import minimize,LinearConstraint
from geom import bary,intersect,depth_at
D=Path(__file__).parent;sys.path.insert(0,__import__('os').path.expandvars('${ANIMAKE_REPO}'))
from base.qa.posed_glb import PosedGLB
P=Path(__import__('os').path.expandvars('${ANIMAKE_MANJU_INDEPENDENT_LID_WORK}/candidate.glb'));sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(P)=='b10806490f415fa7e163a58f326cfdcbc7daae7e98d5e92cb8f1fdd1f43fa49d'
mp=json.loads((D/'private-native-rings.json').read_text());cp=json.loads((D/'private-chart.json').read_text());band=json.loads((D/'private-band.json').read_text());prep=json.loads((D/'preflight.json').read_text());assert prep['source_sha256']==sha(P)
A=PosedGLB(P);surf={n:(i,k,p)for i,k,n,p in A.surfaces()};hnode,hk,hp=surf['head/0'];ha=hp['attributes'];H=A.array(ha['POSITION']);F=A.triangles('head/0',hp);Q,inv=np.unique(H,axis=0,return_inverse=True);G=inv[F]
raw=P.read_bytes();magic,v,total=struct.unpack_from('<4sII',raw);assert (magic,v,total)==(b'glTF',2,len(raw));jl,kind=struct.unpack_from('<II',raw,12);assert kind==0x4e4f534a;j=json.loads(raw[20:20+jl]);off=20+jl;bl,bk=struct.unpack_from('<II',raw,off);assert bk==0x004e4942 and off+8+bl==len(raw);b0=raw[off+8:];buf=bytearray(b0)
def append(a,minmax=False):
 a=np.asarray(a,dtype='<f4');assert a.ndim==2 and a.shape[1]==3 and np.isfinite(a).all()
 while len(buf)%4:buf.append(0)
 offs=len(buf);payload=a.tobytes();buf.extend(payload);v=len(j['bufferViews']);j['bufferViews'].append({'buffer':0,'byteOffset':offs,'byteLength':len(payload),'target':34962})
 k=len(j['accessors']);az={'bufferView':v,'byteOffset':0,'componentType':5126,'count':len(a),'type':'VEC3'}
 if minmax:az.update(min=a.min(0).tolist(),max=a.max(0).tolist())
 j['accessors'].append(az);return k
def normal(P,F):
 t=P[F];N=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]);out=np.zeros_like(P)
 for k in range(3):np.add.at(out,F[:,k],N)
 return out/np.maximum(np.linalg.norm(out,axis=1)[:,None],1e-30)
delta=np.zeros_like(Q);report={};support=np.zeros(len(Q),bool)
for side in ('R',):
 st=time.monotonic();mp0=band[side];rr=np.asarray(mp0['skin_welded_paired_rows']);weight=np.asarray(mp0['arc_weight']);dy=np.asarray(mp0['rim_dy_mm']);active=np.flatnonzero(weight>0);nf=len(active);assert 0<nf<36
 axes=np.asarray(cp[side]['axes']);C=np.asarray(cp[side]['center']);qc=(Q-C)@axes.T*1000;R=qc[rr];P0=R[0,:,:2];P1=P0.copy();P1[:,1]+=dy
 T0=np.roll(P0,-1,axis=0)-np.roll(P0,1,axis=0);T1=np.roll(P1,-1,axis=0)-np.roll(P1,1,axis=0);T0/=np.linalg.norm(T0,axis=1)[:,None];T1/=np.linalg.norm(T1,axis=1)[:,None]
 angles=np.arctan2(T0[:,0]*T1[:,1]-T0[:,1]*T1[:,0],np.sum(T0*T1,axis=1))*weight
 rotation=np.stack((np.stack((np.cos(angles),-np.sin(angles)),axis=1),np.stack((np.sin(angles),np.cos(angles)),axis=1)),axis=1)
 dx=np.zeros((5,36,2));dx[0]=P1-P0
 for k in (1,2):
  offsets=R[k,:,:2]-P0;dx[k]=P1+np.einsum('ijk,ik->ij',rotation,offsets)-R[k,:,:2]
 distance=np.linalg.norm(R[3]-R[4],axis=1);lam=distance/(distance+np.linalg.norm(R[2]-R[3],axis=1));dx[3]=lam[:,None]*dx[2];assert np.all((lam>0)&(lam<1))
 dx[:,weight==0]=0
 mapping=np.full(len(Q),-1,int);factor=np.zeros(len(Q));wcontrol=np.zeros(len(Q));xy=np.zeros((len(Q),2));stationidx=np.full(36,-1,int);stationidx[active]=np.arange(nf)
 for k in range(4):
  ids=rr[k,active];mapping[ids]=stationidx[active];fac=np.ones(nf)if k<3 else lam[active];factor[ids]=fac;wcontrol[ids]=weight[active]*fac;xy[ids]=dx[k,active]
 reg=mapping>=0;assert not np.any(reg&support);support|=reg
 face_ids=np.flatnonzero(np.any(reg[G],axis=1));FF=G[face_ids];orig=qc[FF];oldN=np.cross(orig[:,1]-orig[:,0],orig[:,2]-orig[:,0]);oldA=np.linalg.norm(oldN,axis=1);oldU=oldN/oldA[:,None]
 eye=surf[f'eye.{side}/0'][2];ep=A.array(eye['attributes']['POSITION']);ef=A.triangles(f'eye.{side}/0',eye)[:396];ec=(ep-C)@axes.T*1000;front=ec[ef];lo=front[:,:,:2].min(1);hi=front[:,:,:2].max(1)
 desired=np.array([depth_at(P1[i],front)-R[0,i,2]+.22*weight[i]*min(1.,abs(dy[i]))for i in active])
 # Positive 4-anchored cyclic first difference. All fixed station variables omitted.
 K=4*np.eye(nf);rhs=4*desired
 for i,g in enumerate(np.roll(np.arange(36),-1)):
  a,b=stationidx[i],stationidx[g]
  if a>=0:K[a,a]+=1
  if b>=0:K[b,b]+=1
  if a>=0 and b>=0:K[a,b]-=1;K[b,a]-=1
 ar=[];ac=[];av=[];bv=[];types=[];nopts=[];fixed_bad=[];meta=[];current={}
 def add(f,coef,b,kind):
  var=mapping[f];coef=np.asarray(coef)*factor[f]
  valid=(var>=0)&(np.abs(coef)>1e-12)
  if not valid.any():
   if b>.002:fixed_bad.append((kind,float(b)))
   return
  rid=len(bv);ar.extend([rid]*int(valid.sum()));ac.extend(var[valid].tolist());av.extend(coef[valid].tolist());bv.append(float(b));types.append(kind);meta.append(dict(current,kind=kind))
 for t in (.125,.25,.375,.5,.625,.75,.875,1.):
  p=qc.copy();p[:,:2]+=t*xy;counts=[len(bv),0]
  # For actual each affected triangle, preserve positive signed projection onto its own original physical unit normal.
  for ix,f in enumerate(FF):
   a=p[f];e1,e2=a[1]-a[0],a[2]-a[0];u=oldU[ix];base=float(np.cross(e1,e2)@u)/oldA[ix]
   dxz=np.array([u[0]*(e2[1]-e1[1])+u[1]*(e1[0]-e2[0]),-u[0]*e2[1]+u[1]*e2[0],u[0]*e1[1]-u[1]*e1[0]])
   current={'weight':t,'native_head_face':int(face_ids[ix])};add(f,t*dxz/oldA[ix],.1-base,'orientation')
  nori=len(bv)-counts[0];at=len(bv)
  # Exact projected triangle intersection vertices; local static guard allows real tangency at zero.
  for ix,f in enumerate(FF):
   a=p[f];ab=a[:,:2];cand=np.flatnonzero(((hi>=ab.min(0)-1e-8)&(lo<=ab.max(0)+1e-8)).all(1))
   for k in cand:
    poly=intersect(ab,front[k,:,:2])
    if not len(poly):continue
    for v in poly:
     b=bary(v,ab);c=bary(v,front[k,:,:2])
     if b is None or c is None:continue
     assert b.min()>-1e-6 and c.min()>-1e-6
     b=np.maximum(b,0);b/=b.sum();c=np.maximum(c,0);c/=c.sum()
     margin=.15*t*float(b@wcontrol[f]);target=(c@front[k,:,2]-b@qc[f,2]+margin)/t
     current={'weight':t,'native_head_face':int(face_ids[ix]),'native_optic_front_face':int(k)};add(f,b,target,'depth')
  nopts.append({'weight':t,'actual_signed_area_rows':nori,'actual_polygon_depth_rows':len(bv)-at})
 if fixed_bad:
  (D/'infeasible.json').write_text(json.dumps({'side':side,'fixed_infeasible':fixed_bad[:20],'count':len(fixed_bad)},indent=2)+'\n');raise RuntimeError(('fixed row infeasible',side,len(fixed_bad)))
 mat=coo_matrix((av,(ar,ac)),shape=(len(bv),nf)).tocsr();b=np.asarray(bv);types=np.asarray(types)

 from scipy.optimize import linprog
 from scipy.sparse import hstack,csr_matrix
 assert len(meta)==len(b)==mat.shape[0]
 z0=np.clip(np.linalg.solve(K,rhs),-6,6);init=b-mat@z0
 failure=json.loads((D/'infeasible.json').read_text())
 initial={k:float(init[types==k].max())for k in ('depth','orientation')}
 assert initial==failure['initial'] and len(b)==failure['actual_constraint_rows']
 def witness(idx,lam=None,violation=None):
  a=mat.getrow(idx);d=dict(meta[idx],constraint_index=int(idx),rhs=float(b[idx]),coefficient_L1=float(np.abs(a.data).sum()),box_individual_upper=float(6*np.abs(a.data).sum()))
  if lam is not None:d['dual_lambda']=float(lam)
  if violation is not None:d['residual']=float(violation)
  return d
 ceiling=6*np.asarray(abs(mat).sum(1)).ravel()
 imposs=b-ceiling
 impossible=np.flatnonzero(imposs>.002)
 lp={}
 for kind in ('all','orientation','depth'):
  ii=np.arange(len(b))if kind=='all'else np.flatnonzero(types==kind)
  M=mat[ii];B=b[ii];N=len(ii)
  # Minimize a single uniform violation slack, no model variables emitted.
  constraint=hstack((-M,-csr_matrix(np.ones((N,1)))),format='csr')
  obj=np.r_[np.zeros(nf),1.]
  r=linprog(obj,A_ub=constraint,b_ub=-B,bounds=[(-6,6)]*nf+[(0,None)],method='highs')
  assert r.success
  z=r.x[:-1];slack=float(r.x[-1]);actual=B-M@z
  lam=-r.ineqlin.marginals;dual=float(lam@B-6*np.linalg.norm(M.T@lam,ord=1));ss=float(lam.sum())
  top=np.argsort(lam)[::-1];top=[k for k in top if lam[k]>1e-8][:12]
  worst=np.argsort(actual)[::-1][:8]
  lp[kind]={'rows':N,'minimum_uniform_slack':slack,'actual_max_residual':float(actual.max()),'feasible_under_frozen_.002_tolerance':bool(slack<=.002+1e-8),'dual_box_lower_bound':dual,'dual_weight_sum':ss,'dual_lower_bound_minus_optimum':dual-slack,'top_dual_conflict_rows':[witness(int(ii[k]),lam[k],actual[k])for k in top], 'worst_rows':[witness(int(ii[k]),None,actual[k])for k in worst]}
  # No optimizer z or geometry saved.
 out={'scope':'Read-only mathematical feasibility of exact same frozen R A,b and box; no candidate or fit exported; L original never attempted. LP active variable vector not retained. Mixed depth(mm)/normalized orientation rows use common frozen numerical tolerance .002; separate LPs also reported.','same_frozen_build_source_sha256':sha(D/'build.py'),'matrix_shape':mat.shape,'matrix_nnz':mat.nnz,'matrix_csr_SHA256':hashlib.sha256(mat.indptr.tobytes()+mat.indices.tobytes()+mat.data.tobytes()).hexdigest(),'rhs_SHA256':hashlib.sha256(b.tobytes()).hexdigest(),'original_prefit_max_violation_exact':initial,'individual_impossible_under_box_rows':len(impossible),'strongest_individual_box_witnesses':[witness(int(i),None,imposs[i])for i in np.argsort(imposs)[::-1][:10]if imposs[i]>.002],'lp':lp}
 (D/'feasibility-diagnostic.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
 