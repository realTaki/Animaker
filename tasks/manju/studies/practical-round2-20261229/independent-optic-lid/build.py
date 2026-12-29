"""One actual independent optic shell and constrained existing skin eyelid morph."""
import json,hashlib,sys,struct,copy,time
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix,diags
from scipy.sparse.csgraph import dijkstra
from scipy.sparse.linalg import spsolve
from scipy.optimize import minimize,LinearConstraint
from geom import bary,intersect,depth_at
D=Path(__file__).parent;sys.path.insert(0,__import__('os').path.expandvars('${ANIMAKE_REPO}'))
from base.qa.posed_glb import PosedGLB
P=Path(__import__('os').path.expandvars('${ANIMAKE_MANJU_OPTICAL_TANGENT_WORK}/candidate.glb'));sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(P)=='c0ffcfa29b0891ee834d14aabf51688571838f2fb7f8119ef941df7a928a907d'
mp=json.loads((D/'private-native-rings.json').read_text());cp=json.loads((D/'private-chart.json').read_text());prep=json.loads((D/'preflight.json').read_text());assert prep['source_sha256']==sha(P)
A=PosedGLB(P);S={n:(i,k,p)for i,k,n,p in A.surfaces()}
raw=P.read_bytes();magic,v,total=struct.unpack_from('<4sII',raw);assert (magic,v,total)==(b'glTF',2,len(raw));jl,kind=struct.unpack_from('<II',raw,12);assert kind==0x4e4f534a
j=json.loads(raw[20:20+jl]);off=20+jl;bl,bk=struct.unpack_from('<II',raw,off);assert bk==0x004e4942 and off+8+bl==len(raw);bin0=raw[off+8:];buf=bytearray(bin0)
def append(a,kind,ctype=5126,target=None,minmax=False):
 dtype={5123:'<u2',5125:'<u4',5126:'<f4'}[ctype];a=np.asarray(a,dtype=dtype);assert np.isfinite(a).all()
 while len(buf)%4:buf.append(0)
 offset=len(buf);payload=a.tobytes();buf.extend(payload);vi=len(j['bufferViews'])
 vw={'buffer':0,'byteOffset':offset,'byteLength':len(payload)}
 if target is not None:vw['target']=target
 j['bufferViews'].append(vw);ai=len(j['accessors']);ac={'bufferView':vi,'byteOffset':0,'componentType':ctype,'count':len(a),'type':kind}
 if minmax:ac.update(min=np.atleast_1d(a.min(0)).tolist(),max=np.atleast_1d(a.max(0)).tolist())
 j['accessors'].append(ac);return ai
def normal(P,F):
 t=P[F];n=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]);out=np.zeros_like(P)
 for k in range(3):np.add.at(out,F[:,k],n)
 return out/np.maximum(np.linalg.norm(out,axis=1)[:,None],1e-30)
hn,hk,hp=S['head/0'];ha=hp['attributes'];h=A.array(ha['POSITION']);HF=A.triangles('head/0',hp)
H,hinv=np.unique(h,axis=0,return_inverse=True);G=hinv[HF];E=np.unique(np.sort(np.vstack((G[:,[0,1]],G[:,[1,2]],G[:,[2,0]])),axis=1),axis=0)
L=np.linalg.norm(H[E[:,1]]-H[E[:,0]],axis=1)*1000;assert L.min()>0
ii=np.r_[E[:,0],E[:,1]];jj=np.r_[E[:,1],E[:,0]]
Sg=coo_matrix((np.r_[L,L],(ii,jj)),shape=(len(H),len(H))).tocsr();W=coo_matrix((1/np.r_[L,L],(ii,jj)),shape=Sg.shape).tocsr();lap=diags(np.asarray(W.sum(1)).ravel())-W
hd=np.zeros_like(H);supports=np.zeros(len(H),bool);report={}
def constraint_matrix(Hchart,dy,region,free,front,rim,lr):
 idx=np.full(len(Hchart),-1,int);idx[free]=np.arange(len(free));fids=np.flatnonzero(np.any(region[G],axis=1));Flocal=G[fids]
 lo=front[:,:,:2].min(1);hi=front[:,:,:2].max(1)
 ar=[];ac=[];av=[];bv=[];fixed_bad=0;stats=[]
 for t in (.125,.25,.375,.5,.625,.75,.875,1.):
  p=Hchart.copy();p[:,1]+=t*dy;cnt=0
  for f in Flocal:
   a=p[f];ab=a[:,:2]
   matches=np.flatnonzero(((hi>=ab.min(0)-1e-8)&(lo<=ab.max(0)+1e-8)).all(1))
   if not len(matches):continue
   for k in matches:
    poly=intersect(ab,front[k,:,:2])
    if not len(poly):continue
    for xy in poly:
     b=bary(xy,ab);c=bary(xy,front[k,:,:2])
     if b is None or c is None:continue
     # Numeric polygon intersections are exact to tolerance; use nonnegative normalized barycentric weights.
     assert b.min()>-1e-6 and c.min()>-1e-6
     b=np.maximum(b,0);b/=b.sum();c=np.maximum(c,0);c/=c.sum()
     margin=.15*t*min(1.,max(0.,min(xy[0]-rim[lr[0],0],rim[lr[1],0]-xy[0]))/3.)
     rhs=(c@front[k,:,2]-b@Hchart[f,2]+margin)/t
     var=idx[f];good=(var>=0)&(b>1e-12)
     if not good.any():
      if rhs>.002:fixed_bad+=1
      continue
     row=len(bv);ar.extend([row]*int(good.sum()));ac.extend(var[good].tolist());av.extend(b[good].tolist());bv.append(float(rhs));cnt+=1
  stats.append({'weight':t,'actual_triangle_overlap_constraints':cnt})
 mat=coo_matrix((av,(ar,ac)),shape=(len(bv),len(free))).tocsr()
 return mat,np.asarray(bv),stats,fixed_bad
for side in ('R','L'):
 start=time.monotonic();name=f'eye.{side}/0';n,k,p=S[name];at=p['attributes'];q=A.array(at['POSITION']);F=A.triangles(name,p)
 m=mp[side];cc=cp[side];axes=np.asarray(cc['axes']);C=np.asarray(cc['center']);rr=np.asarray(m['eye_raw_rows']['6']);hs=np.asarray(m['skin_raw_ids']);assert np.array_equal(q[rr],h[hs])
 X=(q-C)@axes.T*1000;R=X[rr];front=X[F];lr=cc['canthi_ring_indices'];up=np.array(cc['upper_ring_indices']);low=np.array(cc['lower_ring_indices'])
 yu=np.interp(R[:,0],R[up,0],R[up,1]);yl=np.interp(R[:,0],R[low,0],R[low,1]);meet=yl+.28*(yu-yl)
 ringdy=.92*(meet-R[:,1]);ringdy[lr]=0
 # First solve tangential field only; exact measured ring x/y, no new optic position.
 dist=dijkstra(Sg,directed=False,indices=hinv[hs],min_only=True);reg=dist<28.
 assert not np.any(reg&supports);supports|=reg;bd=hinv[hs];free_y=np.flatnonzero(reg&~np.isin(np.arange(len(H)),bd));dy=np.zeros(len(H));dy[bd]=ringdy;dy[free_y]=spsolve(lap[free_y][:,free_y].tocsc(),-(lap[free_y][:,bd]@dy[bd]))
 hc=(H-C)@axes.T*1000
 # Target normal depth at actual rim projected destination, with tiny desired positive front clearance.
 desired=np.zeros(36)
 for i in range(36):
  if i not in lr:desired[i]=depth_at(np.array([R[i,0],R[i,1]+ringdy[i]]),front)-R[i,2]+.22*min(1.,abs(ringdy[i]))
 free=np.flatnonzero(reg&~np.isin(np.arange(len(H)),bd[lr]));freeidx=np.full(len(H),-1,int);freeidx[free]=np.arange(len(free))
 K=lap[free][:,free].toarray();K/=np.median(np.diag(K));rhs=np.zeros(len(free))
 for i,pt in enumerate(bd):
  if i in lr:continue
  idx=freeidx[pt];K[idx,idx]+=4.;rhs[idx]+=4.*desired[i]
 mat,b,st,fixed_bad=constraint_matrix(hc,dy,reg,free,front,R,lr)
 assert fixed_bad==0,(side,'fixed triangle constraint infeasible',fixed_bad)
 fun=lambda z:float(.5*z@K@z-rhs@z);jac=lambda z:K@z-rhs
 z=np.clip(np.linalg.solve(K,rhs),-6,6);initial=float(np.max(b-mat@z));active=set();hist=[]
 for it in range(12):
  violation=b-mat@z;mx=float(violation.max())
  if mx<=.002:break
  candidates=np.argsort(violation)[::-1]
  take=[int(a)for a in candidates if violation[a]>.002 and int(a)not in active][:120]
  if not take:raise RuntimeError((side,'constraint generation stalled',mx))
  active.update(take);ids=np.array(sorted(active));M=mat[ids].toarray()
  result=minimize(fun,z,jac=jac,method='SLSQP',bounds=[(-6.,6.)]*len(free),constraints=[LinearConstraint(M,b[ids],np.inf)],options={'ftol':1e-9,'maxiter':200,'disp':False})
  z=result.x;hist.append({'round':it+1,'active_rows':len(ids),'max_violation_mm':float(np.max(b-mat@z)),'iterations':int(result.nit),'success':bool(result.success),'message':str(result.message)})
  print(side,'round',hist[-1],flush=True)
  if not result.success:break
 maxvi=float(np.max(b-mat@z))
 if maxvi>.002:
  (D/'infeasible.json').write_text(json.dumps({'side':side,'constraint_rows':int(mat.shape[0]),'max_violation_mm':maxvi,'history':hist,'bounds_mm':[-6,6]},indent=2)+'\n')
  raise RuntimeError((side,'infeasible fixed prototype',maxvi))
 dz=np.zeros(len(H));dz[free]=z;disp=(dy[:,None]*axes[1]+dz[:,None]*axes[2])/1000;assert np.all(disp[~reg]==0)
 hd+=disp
 # Independent closed true optic posterior, original front raw values untouched.
 depth=prep['eyes'][side]['fixed_posterior_extent_mm'];cap=[];ids=[];num=len(q)
 for phi in np.radians([30,60]):
  qxy=np.cos(phi)*R; qxy[:,2]-=np.sin(phi)*depth
  pxyz=C+qxy@axes/1000.;ids.append(np.arange(num,num+36));num+=36;cap.append(pxyz)
 cap.append((C-depth/1000*axes[2])[None,:]);newP=np.vstack((q,*cap)).astype('<f4')
 addFaces=[];aa=rr
 for bb in ids:
  for a1,a2,b1,b2 in zip(aa,np.roll(aa,-1),bb,np.roll(bb,-1)):
   addFaces.extend([(a2,a1,b1),(a2,b1,b2)])
  aa=bb
 for a1,a2 in zip(aa,np.roll(aa,-1)):addFaces.append((a2,a1,num))
 FF=np.vstack((F,np.asarray(addFaces,int)));assert len(addFaces)==180
 nnew=np.vstack((A.array(at['NORMAL']),normal(newP.astype(float),FF)[len(q):])).astype('<f4')
 UV=A.array(at['TEXCOORD_0']);uvc=UV[m['eye_center_raw_id']];uvs=np.vstack((UV,uvc+np.cos(np.pi/6)*(UV[rr]-uvc),uvc+.5*(UV[rr]-uvc),uvc[None,:])).astype('<f4')
 J=A.array(at['JOINTS_0']);WW=A.array(at['WEIGHTS_0']);assert len(np.unique(J,axis=0))==len(np.unique(WW,axis=0))==1
 JJ=np.vstack((J,np.tile(J[:1],(73,1))));WW=np.vstack((WW,np.tile(WW[:1],(73,1))))
 prim=j['meshes'][j['nodes'][n]['mesh']]['primitives'][k];assert prim['attributes']==at
 prim['attributes']={key:append(arr,typ,ct,34962,key=='POSITION')for key,arr,typ,ct in [('POSITION',newP,'VEC3',5126),('NORMAL',nnew,'VEC3',5126),('TEXCOORD_0',uvs,'VEC2',5126),('JOINTS_0',JJ,'VEC4',5123),('WEIGHTS_0',WW,'VEC4',5126)]}
 prim['indices']=append(FF.ravel(),'SCALAR',5125,34963)
 # Default old row prefix exactly as actual physical original. New closed shell separate.
 report[side]={'constraint_rows':int(mat.shape[0]),'overlap_constraints_by_weight':st,'fixed_canthi_or_exterior_infeasible_rows':fixed_bad,'initial_max_violation_mm':initial,'final_max_violation_mm':maxvi,'rounds':hist,'support_physical_V':int(reg.sum()),'free_normal_V':len(free),'rim_y_range_mm':[float(ringdy.min()),float(ringdy.max())],'normal_delta_range_mm':[float(dz.min()),float(dz.max())],'normal_bound_hits':int(np.isclose(np.abs(z),6.,atol=1e-6).sum()),'max_skin_move_mm':float(np.linalg.norm(disp,axis=1).max()*1000),'actual_optic_old_front_V':len(q),'old_front_T':len(F),'new_posterior_V':73,'new_posterior_T':180,'posterior_extent_mm':depth,'wall_seconds':time.monotonic()-start}
hd=hd[hinv].astype('<f4');assert np.all(hd[~supports[hinv]]==0)
# Actual authored base normals relative welded geometric normals. Neutral base attributes untouched.
qnew=H.copy();dphys=np.zeros_like(H)
for i,k in enumerate(hinv):dphys[k]=hd[i]
assert np.array_equal(dphys[hinv],hd);qnew+=dphys
n0=normal(H,G);n1=normal(qnew,G);na=A.array(ha['NORMAL']);nb=na+(n1-n0)[hinv];nb/=np.maximum(np.linalg.norm(nb,axis=1)[:,None],1e-30)
touch=np.unique(hinv[HF[np.any(np.any(hd!=0,axis=1)[HF],axis=1)]].ravel());mask=np.isin(hinv,touch);dn=np.zeros_like(na,dtype='<f4');dn[mask]=(nb[mask]-na[mask]).astype('<f4')
msh=j['meshes'][j['nodes'][hn]['mesh']];pr=msh['primitives'][hk];assert 'targets'not in pr
pr['targets']=[{'POSITION':append(hd,'VEC3',5126,34962,True),'NORMAL':append(dn,'VEC3',5126,34962)}];msh['weights']=[0.];msh.setdefault('extras',{})['targetNames']=['Blink']
t=append(np.array([0,.2,.4,.6,.8]),'SCALAR',5126,minmax=True);w=append(np.array([0,.5,1,.5,0]),'SCALAR',5126,minmax=True)
j['animations'].append({'name':'Blink and return','samplers':[{'input':t,'output':w,'interpolation':'LINEAR'}],'channels':[{'sampler':0,'target':{'node':hn,'path':'weights'}}]})
j['buffers'][0]['byteLength']=len(buf);js=json.dumps(j,separators=(',',':'),ensure_ascii=False).encode();js+=b' '*((-len(js))%4);buf.extend(b'\0'*((-len(buf))%4))
dest=D/'candidate.glb';dest.write_bytes(struct.pack('<4sII',b'glTF',2,12+8+len(js)+8+len(buf))+struct.pack('<II',len(js),0x4e4f534a)+js+struct.pack('<II',len(buf),0x004e4942)+bytes(buf))
out={'source_sha256':sha(P),'candidate_sha256':sha(dest),'old_BIN_prefix_exact':bytes(buf[:len(bin0)])==bin0,'head_only_Blink_node':hn,'actual_head_raw_moved_rows':int(np.any(hd!=0,axis=1).sum()),'outside_head_support_exact':True,'eye_controls':report}
(D/'build-receipt.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
