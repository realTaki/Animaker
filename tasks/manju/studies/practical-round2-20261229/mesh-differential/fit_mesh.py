"""Actual graph-based displacement-gradient regularization constrained by true native shared rims,
actual ear-root triangle support, and source-frozen observed visual goals. One SLSQP solve.
"""
from pathlib import Path
import sys,json,copy,struct,time,hashlib
from collections import defaultdict
import numpy as np
from scipy.sparse import coo_matrix,csr_matrix,vstack,eye
from scipy.sparse.linalg import splu
from scipy.optimize import minimize
D=Path(__file__).parent;B=D.parent;S=B/'prior-assisted';sys.path.insert(0,str(S));import anatomical_fit as prev
from posed_glb import PosedGLB
T0=time.monotonic();sha=prev.sha;A=prev.A;fit0=json.loads((S/'fit.json').read_text());par=np.array(fit0['actualFitParams']);pf=json.loads((D/'preflight.json').read_text());z=np.load(D/'preflight-private.npz');assert sha(D/'preflight-private.npz')==pf['privatePreflightSHA256'];P,F,ii,idx=z['P'],z['F'],z['ii'],z['idx'];fixed=z['fixed'];free=z['free'];fi=np.flatnonzero(fixed);n=len(P);names=prev.names;groups={k:z[k.replace('.','_')]for k in names};roster={n:(a,j,pr)for a,j,n,pr in A.surfaces()};sk='new-head.craniofacial-skin/0';pr=roster[sk][2];rawP=A.array(pr['attributes']['POSITION']);rawN=A.array(pr['attributes']['NORMAL']);I=A.array(pr['indices']).reshape(-1,3);assert np.array_equal(ii[I],F)
poses=[P]+[(rawP+A.array(t['POSITION']))[idx]for t in pr['targets']];poseN=[rawN]+[rawN+A.array(t['NORMAL'])for t in pr['targets']];assert len(poses)==7
# Actual skin metric differential operator. Gradient coefficient ∇d_f=E(E^TE)^-1 [d1-d0,d2-d0].
E=defaultdict(list)
for f,t in enumerate(F):
 for a,b in zip(t,np.roll(t,-1)):E[tuple(sorted((int(a),int(b))))].append(f)
inter=[(k,v)for k,v in E.items()if len(v)==2];edge=np.asarray([k for k,v in inter]);adj=np.asarray([v for k,v in inter]);el=np.linalg.norm(P[edge[:,1]]-P[edge[:,0]],axis=1);medel=np.median(el)
tri=P[F];U=np.stack((tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=2);gram=U.transpose(0,2,1)@U;G=U@np.linalg.inv(gram);coef=np.concatenate((-G.sum(2,keepdims=True),G),axis=2);area=np.linalg.norm(np.cross(U[:,:,0],U[:,:,1]),axis=1)*.5;assert area.min()>0
rows=[];cols=[];vals=[];r=0
for ix,(a,b)in enumerate(adj):
 w=np.sqrt(el[ix]/medel)
 for j in range(3):
  for f,s in [(a,1),(b,-1)]:
   rows.extend([r]*3);cols.extend(F[f]);vals.extend((s*w*coef[f,j]).tolist())
  r+=1
for f,t in enumerate(F):
 w=np.sqrt(.15*area[f]/np.median(area))
 for j in range(3):rows.extend([r]*3);cols.extend(t);vals.extend((w*coef[f,j]).tolist());r+=1
ww=np.sqrt(.03)/.03
for i in range(n):rows.append(r);cols.append(i);vals.append(ww);r+=1
Op=coo_matrix((vals,(rows,cols)),shape=(r,n)).tocsr();AA=Op[:,free];BB=Op[:,fi];H=(AA.T@AA).tocsc();fac=splu(H);K=AA.T@BB

def response(Q):
 # [4,n,3] actual unit semantic responses, hard boundary/group mapping exact;
 # same physical operator across native source morph endpoints.
 Rr=np.zeros((len(names),n,3));
 for k,name in enumerate(names):
  g=groups[name];Rr[k,g]=prev.affine(name,Q[g],par)-Q[g];Rr[k,free]=fac.solve(-(K@Rr[k,fi]))
 return Rr
Rr=np.stack([response(q)for q in poses]);assert np.isfinite(Rr).all()
# Source previous training-only actual visible support. No held source acquisition in this call.
obsRows,obs=prev.prepare_training();assert len(obs)==16;bounds=np.array([pf['controlAmplitudeUpperBounds'][k]for k in names]);active=np.flatnonzero(bounds>0);assert len(active)>=2
# Actual face normals and constraints for original rest + 6 real native morph endpoints.
def normals(Q):
 t=Q[F];v=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]);d=np.linalg.norm(v,axis=1);return v/np.maximum(d[:,None],1e-30),d
baseN=[];baseArea=[];cosLim=[]
for q in poses:
 nrm,a=normals(q);baseN.append(nrm);baseArea.append(a);ang=np.degrees(np.arccos(np.clip((nrm[adj[:,0]]*nrm[adj[:,1]]).sum(1),-1,1)));lim=np.minimum(180,np.maximum(ang+5.,30.));cosLim.append(np.cos(np.radians(lim)))
baseN=np.array(baseN);baseArea=np.array(baseArea);cosLim=np.array(cosLim)
def full(l):x=np.zeros(len(names));x[active]=l;return x
energyResp=np.stack([Op@Rr[0,k]for k in range(len(names))]);
def candidate_points(l):return np.array(poses)+np.einsum('mkij,k->mij',Rr,full(l),optimize=True)
def source_error(l):
 x=full(l);rr=[]
 for f,k,ob,Q in obs:
  a=names.index(k);pp=Q+x[a]*(prev.affine(k,Q,par)-Q);rr.extend((prev.bbox(prev.project(f,pp))-ob)/6.)
 return np.array(rr)
def objective(l):
 x=full(l);rr=source_error(l);e=np.einsum('kij,k->ij',energyResp,x);return float(np.mean(2*(np.sqrt(1+rr*rr)-1))+.25*np.mean(e*e)+.02*np.mean((1-x)**2))
def constraints(l):
 qq=candidate_points(l);all=[]
 for i,Q in enumerate(qq):
  norm,a=normals(Q);dot=(norm[adj[:,0]]*norm[adj[:,1]]).sum(1);all.append(dot-cosLim[i]);all.append((norm*baseN[i]).sum(1)-np.cos(np.pi/4));floor=np.maximum(1e-12,baseArea[i]*.10);all.append((a-floor)/np.maximum(baseArea[i],1e-12))
 return np.concatenate(all)
zero=np.zeros(len(active));assert constraints(zero).min()>-1e-10
# One exact bounded SLSQP fit. Record every real objective call (not additional candidate exports/held comparisons).
log=[]
def fun(y):
 f=objective(y);log.append({'amplitude':full(y).tolist(),'objective':f});return f
r=minimize(fun,zero,method='SLSQP',bounds=[(0.,float(bounds[k]))for k in active],constraints=[{'type':'ineq','fun':constraints}],options={'maxiter':120,'ftol':1e-8,'eps':1e-6,'disp':False});x=full(r.x);minGuard=float(constraints(r.x).min());q= candidate_points(r.x)
fit={'inputV5SHA256':sha(B/'candidate-v5.glb'),'previousAnalyticFitSHA256':sha(S/'fit.json'),'sourceObservationSHA256':sha(S/'observations.json'),'preflightSHA256':sha(D/'preflight.json'),'designSHA256':sha(D/'solver-design.json'),'nativePhysicalSkinV':n,'nativeSkinT':len(F),'operatorRows':Op.shape[0],'operatorNonzeros':Op.nnz,'actualFreeSkinV':len(free),'fixedSkinV':len(fi),'nativeSourceEndpointCount':len(poses),'sourceTrainObservationCount':len(obs),'controlNames':names,'amplitudeUpperBounds':bounds.tolist(),'fittedAmplitudes':x.tolist(),'proximalSourceRawBBoxMAEBeforePx':float(np.mean(abs(source_error(zero)))*6),'proximalSourceRawBBoxMAEAfterPx':float(np.mean(abs(source_error(r.x)))*6),'minimumActualAllEndpointGeometricGuard':minGuard,'optimizer':{'success':bool(r.success),'status':int(r.status),'message':str(r.message),'iterations':int(r.nit),'objectiveCalls':int(r.nfev),'objective':float(r.fun),'startObjective':objective(zero)},'objectiveLog':log,'durationSeconds':time.monotonic()-T0,'scope':'Actual shared native edge identity and graph-metric gradient jump regularization, source train only, physical ear goal amplitude limited by exact prefit hair clearance. One solver, no held feedback.'}
(D/'fit.json').write_text(json.dumps(fit,indent=2)+'\n');print('actual fit',fit['optimizer'],x,minGuard,fit['proximalSourceRawBBoxMAEAfterPx'],flush=True)
assert r.success and minGuard>=-1e-6,('solver predeclared guard stop',r.message,minGuard)
# Native exact GLB assembly; preserve raw original P/N attributes outside changed support. Same native topology and actual skin morph delta transport.
doc=copy.deepcopy(A.doc);buf=bytearray(A.file.bin);change=[]
def add(arr,ref):
 arr=np.ascontiguousarray(arr,dtype='<f4');ac=copy.deepcopy(doc['accessors'][ref]);assert ac['componentType']==5126 and ac['type']=='VEC3';buf.extend(b'\0'*(-len(buf)%4));off=len(buf);raw=arr.tobytes();buf.extend(raw);bv=len(doc['bufferViews']);doc['bufferViews'].append(dict(buffer=0,byteOffset=off,byteLength=len(raw),target=34962));ac['bufferView']=bv;ac['byteOffset']=0;ac.pop('sparse',None)
 if 'min'in ac:ac['min']=arr.min(0).tolist()
 if 'max'in ac:ac['max']=arr.max(0).tolist()
 ix=len(doc['accessors']);doc['accessors'].append(ac);return ix
# Normal transport uses actual native one-ring deformation least-squares augmented by old/new geometric vertex normal.
neighbors=defaultdict(set)
for a,b in E:neighbors[a].add(b);neighbors[b].add(a)
def smoothNormals(Q):
 t=Q[F];nn=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]);out=np.zeros_like(Q)
 for k in range(3):np.add.at(out,F[:,k],nn)
 return out/np.maximum(np.linalg.norm(out,axis=1,keepdims=True),1e-30)
def skinNormals(old,new,nrm):
 n0=smoothNormals(old);n1=smoothNormals(new);out=nrm.copy();changed=np.linalg.norm(new-old,axis=1)>1e-12;Js=np.repeat(np.eye(3)[None],len(old),axis=0);affect=np.zeros(len(old),bool)
 for i in range(len(old)):
  ids=sorted(neighbors[i]);
  if not (changed[i]or changed[ids].any()):continue
  a=old[ids]-old[i];b=new[ids]-new[i];l=np.median(np.linalg.norm(a,axis=1));A0=np.r_[a,n0[i,None]*l];B0=np.r_[b,n1[i,None]*l];Jt=np.linalg.lstsq(A0,B0,rcond=1e-9)[0];Js[i]=Jt.T;affect[i]=True
  assert abs(np.linalg.det(Js[i]))>1e-6,'unresolved one-ring normal Jacobian'
 ids=np.flatnonzero(affect[ii]);ns=np.linalg.solve(Js[ii[ids]].transpose(0,2,1),nrm[ids,:,None]).squeeze(2);ns/=np.maximum(np.linalg.norm(ns,axis=1,keepdims=True),1e-30);out[ids]=ns;return out
newSkin=np.array([Q[ii]for Q in q]);newNormal=np.array([skinNormals(o,w,nm)for o,w,nm in zip(poses,q,poseN)])
# Because skin graph-metric affine response is evaluated in material coordinates, original raw seams still coincide.
def write(name,newP,newN):
 node,j,pr=roster[name];dst=doc['meshes'][doc['nodes'][node]['mesh']]['primitives'][j];a=pr['attributes'];oldP=A.array(a['POSITION']);oldN=A.array(a['NORMAL']);changed=(newP[0].astype('<f4')!=oldP.astype('<f4')).any(1)
 if not changed.any()and np.array_equal(newP[1:].astype('<f4'),np.array([oldP+A.array(t['POSITION'])for t in pr.get('targets',[])],dtype='<f4')):return
 dst['attributes']['POSITION']=add(newP[0],a['POSITION']);dst['attributes']['NORMAL']=add(newN[0],a['NORMAL']);
 for k,t in enumerate(pr.get('targets',[])):
  dst['targets'][k]['POSITION']=add(newP[k+1]-newP[0],t['POSITION']);dst['targets'][k]['NORMAL']=add(newN[k+1]-newN[0],t['NORMAL'])
 change.append({'name':name,'nativeChangedRestPositionRows':int(changed.sum()),'maxRestDeltaMm':float(np.linalg.norm(newP[0]-oldP,axis=1).max()*1000),'nativeMorphs':len(pr.get('targets',[]))})
write(sk,newSkin,newNormal)
# True original eye/ear physical components (affine portions of same source-informed control shape, exact shared ring support).
for k,name in enumerate(names):
 if x[k]==0:continue
 side=name[-1];part='new-head.eye-optical-'+side+'/0' if name.startswith('eye')else'new-head.ear.'+side+'/0';pr=roster[part][2];p=A.array(pr['attributes']['POSITION']);nm=A.array(pr['attributes']['NORMAL']);Ps=np.stack([p]+[p+A.array(t['POSITION'])for t in pr['targets']]);Ns=np.stack([nm]+[nm+A.array(t['NORMAL'])for t in pr['targets']]);Q=np.stack([u+x[k]*(prev.affine(name,u,par)-u)for u in Ps]);scale0=par[:2].tolist()+[1.] if name.startswith('eye')else par[6:9];s=1+x[k]*(np.array(scale0)-1);N=Ns/s;N/=np.maximum(np.linalg.norm(N,axis=2,keepdims=True),1e-30);write(part,Q,N)
 if name.startswith('eye'):
  # True exact optical boundary vs native skin raw duplicate map at every rest/morph endpoint.
  rm=np.array([np.argmin(np.linalg.norm(P-q0,axis=1))for q0 in p[:24]]);assert np.max(abs(Q[:,:24]-q[:,rm]))<1e-10
# Physically reconstruct V5 eyeliner on original actual host triangles (no arbitrary translation).
for side in ('R','L'):
 name='new-head.upper-eyeliner-'+side+'/0';pr=roster[name][2];oldP=A.array(pr['attributes']['POSITION']);oldN=A.array(pr['attributes']['NORMAL']);Ps=np.stack([oldP]+[oldP+A.array(t['POSITION'])for t in pr['targets']]);Ns=np.stack([oldN]+[oldN+A.array(t['NORMAL'])for t in pr['targets']]);parent=z['liner_parent_'+side];bar=z['liner_bary_'+side];rawEnds=np.stack([rawP]+[rawP+A.array(t['POSITION'])for t in roster[sk][2]['targets']]);d=newSkin-rawEnds;Q=Ps+np.einsum('ni,mnij->mnj',bar,d[:,I[parent]],optimize=True);I0=A.array(pr['indices']).reshape(-1,3);N=[]
 for o,nw,na in zip(Ps,Q,Ns):
  v=nw[I0];u=np.cross(v[:,1]-v[:,0],v[:,2]-v[:,0]);u/=np.maximum(np.linalg.norm(u,axis=1,keepdims=True),1e-30);ns=na.copy();ch=np.any(abs(nw[I0]-o[I0])>1e-12,axis=(1,2));ns[I0[ch]]=u[ch,None,:];N.append(ns)
 write(name,Q,np.asarray(N))
buf.extend(b'\0'*(-len(buf)%4));doc['buffers'][0]['byteLength']=len(buf);js=json.dumps(doc,separators=(',',':')).encode();js+=b' '*(-len(js)%4);out=D/'candidate-mesh-differential.glb';out.write_bytes(struct.pack('<4sIII4s',b'glTF',2,len(js)+len(buf)+28,len(js),b'JSON')+js+struct.pack('<I4s',len(buf),b'BIN\0')+buf)
C=PosedGLB(out);assert sum(len(p.triangles)for p in C.parts())==34824;assert C.doc['animations']==A.doc['animations'] and C.doc['skins']==A.doc['skins'];assert C.file.bin[:len(A.file.bin)]==A.file.bin
receipt={'candidateSHA256':sha(out),'inputV5SHA256':sha(B/'candidate-v5.glb'),'fitSHA256':sha(D/'fit.json'),'preflightSHA256':sha(D/'preflight.json'),'changedNativeGeometry':change,'actualNativeTriangleCount':34824,'nativeOriginalBINPrefixExact':True,'nativeRawClipsSkinBindingsExact':True,'executionSeconds':time.monotonic()-T0};(D/'candidate-freeze.json').write_text(json.dumps(receipt,indent=2)+'\n');print(receipt,flush=True)
