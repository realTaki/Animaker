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
for side in ('R','L'):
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
 ar=[];ac=[];av=[];bv=[];types=[];nopts=[];fixed_bad=[]
 def add(f,coef,b,kind):
  var=mapping[f];coef=np.asarray(coef)*factor[f]
  valid=(var>=0)&(np.abs(coef)>1e-12)
  if not valid.any():
   if b>.002:fixed_bad.append((kind,float(b)))
   return
  rid=len(bv);ar.extend([rid]*int(valid.sum()));ac.extend(var[valid].tolist());av.extend(coef[valid].tolist());bv.append(float(b));types.append(kind)
 for t in (.125,.25,.375,.5,.625,.75,.875,1.):
  p=qc.copy();p[:,:2]+=t*xy;counts=[len(bv),0]
  # For actual each affected triangle, preserve positive signed projection onto its own original physical unit normal.
  for ix,f in enumerate(FF):
   a=p[f];e1,e2=a[1]-a[0],a[2]-a[0];u=oldU[ix];base=float(np.cross(e1,e2)@u)/oldA[ix]
   dxz=np.array([u[0]*(e2[1]-e1[1])+u[1]*(e1[0]-e2[0]),-u[0]*e2[1]+u[1]*e2[0],u[0]*e1[1]-u[1]*e1[0]])
   add(f,t*dxz/oldA[ix],.1-base,'orientation')
  nori=len(bv)-counts[0];at=len(bv)
  # Exact projected triangle intersection vertices; local static guard allows real tangency at zero.
  for f in FF:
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
     add(f,b,target,'depth')
  nopts.append({'weight':t,'actual_signed_area_rows':nori,'actual_polygon_depth_rows':len(bv)-at})
 if fixed_bad:
  (D/'infeasible.json').write_text(json.dumps({'side':side,'fixed_infeasible':fixed_bad[:20],'count':len(fixed_bad)},indent=2)+'\n');raise RuntimeError(('fixed row infeasible',side,len(fixed_bad)))
 mat=coo_matrix((av,(ar,ac)),shape=(len(bv),nf)).tocsr();b=np.asarray(bv);types=np.asarray(types)
 fun=lambda z:float(.5*z@K@z-rhs@z);jac=lambda z:K@z-rhs;z=np.clip(np.linalg.solve(K,rhs),-6,6);init=b-mat@z;keep=set();hist=[]
 for it in range(12):
  violation=b-mat@z;mx=float(violation.max())
  if mx<=.002:break
  take=[int(a)for a in np.argsort(violation)[::-1]if violation[a]>.002 and int(a)not in keep][:120]
  if not take:break
  keep.update(take);idx=np.array(sorted(keep));result=minimize(fun,z,jac=jac,method='SLSQP',bounds=[(-6.,6.)]*nf,constraints=[LinearConstraint(mat[idx].toarray(),b[idx],np.inf)],options={'ftol':1e-9,'maxiter':200,'disp':False});z=result.x
  hist.append({'round':it+1,'active_rows':len(idx),'max_violation':float(np.max(b-mat@z)),'iterations':int(result.nit),'success':bool(result.success),'message':str(result.message)})
  print(side,hist[-1],flush=True)
  if not result.success:break
 final=b-mat@z
 if final.max()>.002:
  f={'side':side,'actual_constraint_rows':len(b),'orientation_rows':int((types=='orientation').sum()),'depth_rows':int((types=='depth').sum()),'actual_max_violation':{k:float(final[types==k].max())for k in ('orientation','depth')},'initial':{k:float(init[types==k].max())for k in ('orientation','depth')},'history':hist,'bounds_mm':[-6,6],'weights':nopts,'fixed_constraint_failure_count':len(fixed_bad)}
  (D/'infeasible.json').write_text(json.dumps(f,indent=2)+'\n');raise RuntimeError(('one structural arm infeasible',side,f['actual_max_violation']))
 zz=np.zeros(len(Q));zz[reg]=factor[reg]*z[mapping[reg]];dc=np.column_stack((xy,zz));move=dc@axes/1000.;assert np.all(move[~reg]==0)
 delta+=move
 report[side]={'active_stations':nf,'moving_welded_V':int(reg.sum()),'paired_R3_lambda_minmax':[float(lam.min()),float(lam.max())],'max_tangent_rotation_deg':float(np.degrees(np.abs(angles)).max()),'actual_depth_rows':int((types=='depth').sum()),'actual_signed_area_rows':int((types=='orientation').sum()),'actual_constraint_samples':nopts,'initial_max_violation':{k:float(init[types==k].max())for k in ('depth','orientation')},'final_max_violation':{k:float(final[types==k].max())for k in ('depth','orientation')},'normal_delta_minmax_mm':[float(z.min()),float(z.max())],'bound_hits':int(np.isclose(np.abs(z),6,atol=1e-6).sum()),'actual_max_move_mm':float(np.linalg.norm(move,axis=1).max()*1000),'history':hist,'wall_seconds':time.monotonic()-st}
 # Directly prove entire protected prior face witnesses are outside actual support.
for f in [1861,6671,6616,9933,10352,10392,10394,10395,10468]:assert np.all(delta[G[f]]==0)
dp=delta[inv].astype('<f4');assert np.all(dp[~support[inv]]==0);zz=np.zeros_like(Q)
for i,k in enumerate(inv):zz[k]=dp[i]
assert np.array_equal(zz[inv],dp)
na=A.array(ha['NORMAL']);nb=na+(normal(Q+zz,G)-normal(Q,G))[inv];nb/=np.maximum(np.linalg.norm(nb,axis=1)[:,None],1e-30);touch=np.unique(inv[F[np.any(np.any(dp!=0,axis=1)[F],axis=1)]].ravel());mask=np.isin(inv,touch);dn=np.zeros_like(dp);dn[mask]=(nb[mask]-na[mask]).astype('<f4')
pr=j['meshes'][j['nodes'][hnode]['mesh']]['primitives'][hk];assert len(pr['targets'])==1 and A.morph_names(hnode)==['Blink']
pr['targets'][0]={'POSITION':append(dp,True),'NORMAL':append(dn)}
j['buffers'][0]['byteLength']=len(buf);js=json.dumps(j,separators=(',',':'),ensure_ascii=False).encode();js+=b' '*((-len(js))%4);buf.extend(b'\0'*((-len(buf))%4));dest=D/'candidate.glb'
dest.write_bytes(struct.pack('<4sII',b'glTF',2,12+8+len(js)+8+len(buf))+struct.pack('<II',len(js),0x4e4f534a)+js+struct.pack('<II',len(buf),0x004e4942)+bytes(buf))
out={'source_sha256':sha(P),'candidate_sha256':sha(dest),'original_BIN_prefix_exact':bytes(buf[:len(b0)])==b0,'only_active_head_Blink_P_N_targets_replaced':True,'all9_prior_failure_face_vertices_exact':True,'head_moved_raw_rows':int(np.any(dp!=0,axis=1).sum()),'head_moved_welded_rows':int(np.any(zz!=0,axis=1).sum()),'eyes':report}
(D/'build-receipt.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
