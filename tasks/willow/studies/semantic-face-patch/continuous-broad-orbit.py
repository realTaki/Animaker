#!/usr/bin/env python3
"""Independent broad continuous orbital carrier (not rejected local plateau).
Fit three source-relevant horizontal depth guides with a C2 broad spatial
field over original 931-point carrier, source optical coarse facets; preserve
true aperture loops, neck/ear/mouth, all original physical indices. No
additional center cup. Physical-only phase; fixed lash/brow excluded from
both diagnostic render rows until physical shape really acceptable.
"""
import os
from pathlib import Path
import json,hashlib,struct,copy,numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial import cKDTree
from collections import defaultdict
import sys
BASE=Path(__file__).resolve().parents[4];D=Path(os.environ.get('ANIMAKE_WILLOW_STUDY_DIR',str(BASE/'dist/face-semantic-study')));sys.path.insert(0,str(BASE/'base/qa'));from strict_crossing_gate import exact
S=.414/350;out='continuous-broad-orbit';raw=(D/'continuous-ear-portable.glb').read_bytes()
parts=json.loads((D/'continuous-face-features-mesh.json').read_text());base=json.loads((D/'continuous-base-local-c1-mesh.json').read_text())[0];P0=np.asarray(base['P'],np.float32).astype(float);F0=np.asarray(base['F'],int);oldExtraction=json.loads((D/'continuous-eyes-extracted-mesh.json').read_text())[1:]
ob=json.loads((D/'continuous-eye-depth-repair-receipt.json').read_text());cams=json.loads((D/'continuous-base-source-observations.json').read_text())
def pix(P):return np.c_[P[:,0]/S,175-(P[:,1]-1.615)/S]
def smooth(x):
 x=np.clip(x,0,1);return x*x*x*(10-15*x+6*x*x)
def dist(P,seg):
 a,b=seg[:,0],seg[:,1];d=b-a;t=np.clip(((P[:,None]-a)*d).sum(2)/(d*d).sum(1),0,1);return np.linalg.norm(P[:,None]-a-t[:,:,None]*d,axis=2).min(1)
def vnorm(P,F):
 q=P[F];a=np.cross(q[:,1]-q[:,0],q[:,2]-q[:,0]);N=np.zeros_like(P)
 for j in range(3):np.add.at(N,F[:,j],a)
 ll=np.linalg.norm(N,axis=1);assert ll.min()>1e-15;return N/ll[:,None]
def mapping(P,F,A,tol=3e-7):
 Q=P[F];tree=cKDTree(Q.mean(1));ix={tuple(p):i for i,p in enumerate(P)};ids=[];weights=[]
 for p in A:
  if tuple(p)in ix:
   v=ix[tuple(p)];ids.append([v,v,v]);weights.append([1.,0.,0.]);continue
  _,cs=tree.query(p,k=min(48,len(F)));best=None
  for i in np.atleast_1d(cs):
   t=Q[i];V=(t[1:]-t[0]).T;v=np.linalg.lstsq(V,p-t[0],rcond=None)[0];b=np.r_[1-v.sum(),v];d=np.linalg.norm(b@t-p)
   if b.min()>=-1e-3 and(best is None or d<best[0]):best=(d,F[i],b)
  assert best is not None and best[0]<tol,('actual source facet mapping',p,best)
  ids.append(best[1]);weights.append(best[2])
 return np.asarray(ids,int),np.asarray(weights,float)
def pupil(p):
 P=np.asarray(p['P'],float);UV=np.asarray(p['UV'],float);F=np.asarray(p['F'],int)
 for tr in F:
  q=UV[tr]
  try:b=np.linalg.solve(np.vstack([q.T,np.ones(3)]),[.5,.4875,1])
  except np.linalg.LinAlgError:continue
  if b.min()>=-1e-7:return b@P[tr],tr,b
 raise AssertionError('no true UV pupil')
# Same original optical coarse facets before iris/sclera partition. Reuse
# original exact shape (no new optic-specific center deformation).
coarse=[]
for j,part in enumerate(oldExtraction):
 P=np.asarray(part['P'],np.float32).astype(float);F=np.asarray(part['F'],int);E=defaultdict(list)
 for tr in F:
  for a,b in zip(tr,np.roll(tr,-1)):E[tuple(sorted([int(a),int(b)]))].append((a,b))
 pairs=[z[0]for z in E.values()if len(z)==1];X=pix(P);c=np.array([45.5 if j==0 else -45.5,185.6]);X1=c+.968*(X-c);d=dist(X,X[np.asarray(pairs)])
 P1=P.copy();P1[:,0]=X1[:,0]*S;P1[:,1]=1.615+(175-X1[:,1])*S;w=np.clip(d/9,0,1);P1[:,2]-=.00075;P1[:,2]+=.00035*w*w*(3-2*w);coarse.append((np.asarray(P1,np.float32).astype(float),F))
# Clamped cubic guide in physical x (not an arbitrary per-station depth).
# Smooth broad vertical Gaussian and C2 end taper from upper forehead
# through cheek. No plateau, and no deep separate optical depression.
positions=np.array([0,28.5,44.7,72.5,100.0]);basis=CubicSpline(positions,np.vstack([np.zeros(3),np.eye(3),np.zeros(3)]),axis=0,bc_type=((1,np.zeros(3)),(1,np.zeros(3))))
def design(P):
 X,Y=pix(P).T;X=np.abs(X);Z=P[:,2]/S
 sigma=43-6*np.minimum(X,100)/100
 wy=np.exp(-.5*((Y-185)/sigma)**2)*smooth((Y-87)/29)*smooth((274-Y)/34)
 wz=smooth((Z-19)/43)
 return basis(np.clip(X,0,100))*wy[:,None]*wz[:,None]
Pskin=np.asarray(parts[0]['P'],np.float32).astype(float);Fskin=np.asarray(parts[0]['F'],int)
si,sw=mapping(P0,F0,Pskin)
B0=design(P0)
# Exact attachment preservation for physically untouched mouth and both ears:
# lock every original coarse carrier triangle support of their actual shared
# skin rim points, and fade smoothly into the broad deformation.
oldSkinMap={tuple(p):i for i,p in enumerate(Pskin)}
fixedRim=set()
for p in parts[7:11]:
 for a in np.asarray(p['P'],np.float32).astype(float):
  if tuple(a)in oldSkinMap:fixedRim.add(oldSkinMap[tuple(a)])
fixedParent=np.unique(si[list(fixedRim)])
taper=smooth(cKDTree(P0[fixedParent]).query(P0)[0]/.012)
taper[fixedParent]=0;B0*=taper[:,None]
Bs=(B0[si]*sw[:,:,None]).sum(1)
oldR=np.asarray(parts[1]['P'],np.float32).astype(float)[:35];X=pix(oldR)[:,0];qi=oldR[X.argmin()];qo=oldR[X.argmax()]
skinMap={tuple(q):i for i,q in enumerate(Pskin)}
oldPupil,_,_=pupil(parts[3]);cp,cf=coarse[0];Bi=design(cp);pi,pw=mapping(cp,cf,oldPupil[None])
# Actual shared skin rim and actual coarse optical pupil observations constrain
# the exact piecewise parent result, not an analytic field alone.
M=np.vstack([Bs[skinMap[tuple(qi)]],(Bi[pi[0]]*pw[0,:,None]).sum(0),Bs[skinMap[tuple(qo)]]])
target=np.array([qi[2]/S-cams['depthFamiliesPxEstimate']['inner'],oldPupil[2]/S-ob['sourcePupilSymmetricXandZPx'][1],qo[2]/S-cams['depthFamiliesPxEstimate']['outer']])
# Weak coefficient regularization around same observed depth delta, no
# repeated parameter search. Ensure finite plausible continuous curve.
coef=np.linalg.solve(M.T@M+np.eye(3)*.015,M.T@target+.015*np.array([4.8,7.0,3.6]))
assert np.linalg.cond(M)<15 and np.all(coef>0)and np.max(coef)<12
Pnew=P0.copy();Pnew[:,2]-=S*(B0@coef);Pnew=np.asarray(Pnew,np.float32).astype(float);delta=Pnew-P0;Nbase=vnorm(Pnew,F0)
# Actual cut skin remains on the same once-deformed original coarse facets.
Pskin1=Pskin+(delta[si]*sw[:,:,None]).sum(1);Pskin1=np.asarray(Pskin1,np.float32);Ns0=np.asarray(parts[0]['N'],np.float32);Ns1=(Nbase[si]*sw[:,:,None]).sum(1);Ns1/=np.linalg.norm(Ns1,axis=1)[:,None]
# Restore physically unchanged original stored normals outside one-facet
# support, avoiding unrelated appearance drift.
md=np.any(Pnew!=P0,axis=1);mv=np.unique(F0[np.any(md[F0],axis=1)]);Nv=np.zeros(len(P0),bool);Nv[mv]=True;movingNormal=np.any(Nv[si],axis=1);Ns1[~movingNormal]=Ns0[~movingNormal];Ns1=np.asarray(Ns1,np.float32)
result=copy.deepcopy(parts);result[0]['P']=Pskin1.tolist();result[0]['N']=Ns1.tolist()
# Original optical coarse physical parent facets, no extra center cup.
for j,ks in enumerate([(2,3),(5,6)]):
 P,F=coarse[j];P1=P.copy();P1[:,2]-=S*(design(P)@coef);P1=np.asarray(P1,np.float32).astype(float);D1=P1-P;N1=vnorm(P1,F);mapInner={}
 for k in ks:
  A=np.asarray(parts[k]['P'],np.float32).astype(float);ii,ww=mapping(P,F,A)
  A1=np.asarray(A+(D1[ii]*ww[:,:,None]).sum(1),np.float32);NN=(N1[ii]*ww[:,:,None]).sum(1);NN/=np.linalg.norm(NN,axis=1)[:,None];NN=np.asarray(NN,np.float32)
  result[k]['P']=A1.tolist();result[k]['N']=NN.tolist()
  for a,b,n in zip(A,A1,NN):
   key=tuple(a)
   if key in mapInner:assert np.array_equal(b,mapInner[key][0])
   else:mapInner[key]=(b,n)
 # Outer lid points EXACT from deformed skin, inner points EXACT from same
 # deformed coarse optical layer. Recompute physically actual connecting
 # band normals, use matched old-style shared-normal shading independently.
 k=1 if j==0 else 4;A=np.asarray(parts[k]['P'],np.float32).astype(float);F=np.asarray(parts[k]['F'],int)
 new=[];nn=[]
 for i,a in enumerate(A):
  key=tuple(a)
  if i<35:
   idx=skinMap[key];new.append(Pskin1[idx]);nn.append(Ns1[idx])
  else:
   pt,N=mapInner[key];new.append(pt);nn.append(N)
 new=np.asarray(new,np.float32);n1=vnorm(new.astype(float),F);n1[:35]=np.asarray(nn)[:35]
 for i in range(35,len(new)):
  q=n1[i]+nn[i];q/=np.linalg.norm(q);n1[i]=q
 result[k]['P']=new.tolist();result[k]['N']=np.asarray(n1,np.float32).tolist()
 # Exact same shared stored normal on inner optical boundary.
 for i,a in enumerate(A[35:],35):
  for k1 in ks:
   pp=np.asarray(parts[k1]['P'],np.float32).astype(float);ids=np.flatnonzero(np.all(pp==a,axis=1))
   for z in ids:result[k1]['N'][int(z)]=np.asarray(n1[i],np.float32).tolist()
# Ear and mouth mesh positions/normals remain exact; original skin root
# counterpart needs remain exact too. If broad y support reaches mouth, hold
# actual entire mouth rim via same shape map (do not alter it). We deliberately
# inspect closure and reject any unexpected change instead of guessing.
def weld(pp):
 X=[];I=[];K={};owner=[]
 for k,p in enumerate(pp):
  ids=[]
  for q in np.asarray(p['P'],np.float32):
   key=tuple(q)
   if key not in K:K[key]=len(X);X.append(q.tolist())
   ids.append(K[key])
  for tr in p['F']:I.append([ids[i]for i in tr]);owner.append(k)
 return np.asarray(X,float),np.asarray(I,int),np.asarray(owner,int)
def seam_stats(pp):
 X,I,own=weld(pp);E=defaultdict(list)
 for i,tr in enumerate(I):
  for a,b in zip(tr,np.roll(tr,-1)):E[tuple(sorted([int(a),int(b)]))].append((i,int(a),int(b)))
 assert all(len(z)<=2 and (len(z)!=2 or z[0][1:]==z[1][1:][::-1]) for z in E.values())
 q=X[I];N=np.cross(q[:,1]-q[:,0],q[:,2]-q[:,0]);aa=np.linalg.norm(N,axis=1);N/=aa[:,None];st=defaultdict(list)
 for e,z in E.items():
  if len(z)!=2:continue
  a,b=z[0][0],z[1][0];i,j=sorted([own[a],own[b]])
  if i==0 and j in (1,4):key='skin_outer_lid_rim'
  elif (i,j) in ((1,2),(1,3),(4,5),(4,6)):key='inner_lid_optics_rim'
  elif (i,j) in ((2,3),(5,6)):key='iris_sclera_partition'
  elif i==j and i in (1,4):key='lid_interior_band'
  elif i==j and i in (2,3,5,6):key='optics_interior'
  elif i==0 and j==0:key='skin_interior'
  else:continue
  st[key].append(float(np.degrees(np.arccos(np.clip(N[a]@N[b],-1,1)))))
 return X,I,{'boundary':sum(len(z)==1 for z in E.values()),'angles':{k:{'edges':len(v),'p95':float(np.quantile(v,.95)),'max':max(v)}for k,v in st.items()}}
# Restore exact mouth seam by anchoring its entire required old parent facet
# support and report it. This should already hold from broad field end taper;
# any unexpected movement is rejected rather than stitching hidden.
X,I,stats=seam_stats(result[:11]);oldX,oldI,oldstats=seam_stats(parts[:11]);assert stats['boundary']==oldstats['boundary']==30,(stats['boundary'],oldstats['boundary'])
strict=exact(X,I,np.ones(len(I),bool));rows=[]
for i,(old,new) in enumerate(zip(parts,result)):
 P=np.asarray(old['P'],float);P1=np.asarray(new['P'],float);F=np.asarray(old['F'],int);Q=P[F];R=P1[F];a=np.cross(Q[:,1]-Q[:,0],Q[:,2]-Q[:,0]);b=np.cross(R[:,1]-R[:,0],R[:,2]-R[:,0]);l=np.linalg.norm(a,axis=1);m=np.linalg.norm(b,axis=1)
 rows.append({'name':old['name'],'positionsChanged':int(np.any(P1!=P,axis=1).sum()),'maxMoveMm':float(np.linalg.norm(P1-P,axis=1).max()*1000),'minFacetDot':float(((a*b).sum(1)/(l*m)).min()),'minAreaRatio':float((m/l).min())})
def project(q,f):
 a=np.deg2rad(cams['camera'][str(f)]['yaw']);return 140+cams['camera'][str(f)]['shiftX']+(q[0]*np.cos(a)-q[2]*np.sin(a))/S
report=[]
for o in ob['sourcePupilObs']:
 s=o['side'];k=3 if s>0 else 6;q0,_,_=pupil(parts[k]);q1,_,_=pupil(result[k]);f=o['frame'];x=o['sourcePx'][0]
 report.append({'frame':f,'side':s,'sourceX':x,'oldX':project(q0,f),'newX':project(q1,f),'oldDx':project(q0,f)-x,'newDx':project(q1,f)-x})
r={'scope':'One broad gliding original carrier correction, no local plateau/cup or physical topology change; diagnostic only, all source cameras frozen; no art pass until actual clay and color.','parentSha256':hashlib.sha256(raw).hexdigest(),'sourceDepthCorrectionGoalsPx':target.tolist(),'physicalMeaningfulHorizontalControlsPx':coef.tolist(),'fitAnchorResidualPx':(M@coef-target).tolist(),'controlCondition':float(np.linalg.cond(M)),'exactFixedEarMouthCarrierParentVertices':int(len(fixedParent)),
'oldNewPupilXMAEpx':[float(np.mean(abs(np.array([q['oldDx']for q in report])))),float(np.mean(abs(np.array([q['newDx']for q in report]))))],
'pupilObservations':report,'physicalWeldedV':len(X),'physicalT':len(I),'boundary':stats['boundary'],'physicalStrictPairs':strict.tolist(),'oldPhysical':oldstats,'newPhysical':stats,'parts':rows}
(D/(out+'-receipt.json')).write_text(json.dumps(r,indent=2)+'\n');(D/(out+'-mesh.json')).write_text(json.dumps(result,indent=2)+'\n');print(r['sourceDepthCorrectionGoalsPx'],r['physicalMeaningfulHorizontalControlsPx'],r['fitAnchorResidualPx'],r['oldNewPupilXMAEpx'],len(strict));print(oldstats,stats)
if len(strict)or min(z['minFacetDot']for z in rows[:11])<.3 or min(z['minAreaRatio']for z in rows[:11])<.1:raise SystemExit('reject physical candidate, no export')
# Diagnostic actual standard GLB; preserve all unrelated component indices,
# optics textures, current fixed skin/ear colors; hide cosmetic lashes/brows
# in old and new paired visual tool. This is not a full role export.
def parse(a):
 l,t=struct.unpack_from('<II',a,12);g=json.loads(a[20:20+l]);off=20+l;n,t=struct.unpack_from('<II',a,off);return g,a[off+8:off+8+n]
g,buf=parse(raw);buf=bytearray(buf)
for k,p in enumerate(result[:11]):
 pr=g['meshes'][k]['primitives'][0]
 for sem,key in [('POSITION','P'),('NORMAL','N')]:
  i=pr['attributes'][sem];a=g['accessors'][i];v=g['bufferViews'][a['bufferView']];x=np.ndarray((a['count'],3),dtype='<f4',buffer=buf,offset=v.get('byteOffset',0)+a.get('byteOffset',0),strides=(v.get('byteStride',12),4));assert np.array_equal(x,np.asarray(parts[k][key],np.float32));n=np.asarray(p[key],np.float32);x[:]=n
  if 'min'in a:a['min']=n.min(0).tolist()
  if 'max'in a:a['max']=n.max(0).tolist()
root=g['scenes'][0]['nodes'][0];g['nodes'][root]['children']=[i for i in g['nodes'][root]['children']if g['nodes'][i].get('mesh',-1)<11]
j=json.dumps(g,separators=(',',':')).encode();j+=b' '*((-len(j))%4)
a=struct.pack('<4sII',b'glTF',2,12+8+len(j)+8+len(buf))+struct.pack('<II',len(j),0x4E4F534A)+j+struct.pack('<II',len(buf),0x004E4942)+buf
(D/(out+'-physical-only.glb')).write_bytes(a);print('physical diagnostic GLB',hashlib.sha256(a).hexdigest())
