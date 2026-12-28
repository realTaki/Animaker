#!/usr/bin/env python3
"""One original fixed 3D depth correction from manually observed true pupils
and source canthi, existing actual skin aperture topology and physical optics.
No per-camera correction, pupil shape enlargement or skin material refit.
All ear/mouth/neck/other geometry and existing material accessors locked.
"""
import os
from pathlib import Path
import json,hashlib,struct,copy,runpy,numpy as np
from collections import defaultdict
from scipy.optimize import least_squares,linprog
import sys
BASE=Path(__file__).resolve().parents[4];D=Path(os.environ.get('ANIMAKE_WILLOW_STUDY_DIR',str(BASE/'dist/face-semantic-study')));sys.path.insert(0,str(BASE/'base/qa'));from strict_crossing_gate import exact
from planar_surface_cut import area,clip,ccwpoly
S=.414/350;src='continuous-ear-portable';out='continuous-eye-depth-repair'
Pdata=json.loads((D/'continuous-face-features-mesh.json').read_text());camdata=json.loads((D/'continuous-base-source-observations.json').read_text());cams=camdata['camera'];source=D/(src+'.glb');raw=source.read_bytes()
# Manual actual visible dark pupil center observations, source grid inspected.
# Approximate ±1px digitization and source AI/camera model uncertainties.
# R/L sign physical side. Occluded pupil omitted.
obs=[(0,-1,96.4,184.8),(0,1,184.8,184.7),(50,-1,53.5,186.5),(50,1,110.1,183.2),(80,1,59.2,185.5),(190,-1,222.8,185.9),(210,-1,175.8,183.9),(210,1,232.8,186.5)]
A=[];b=[]
for f,s,x,y in obs:
 a=np.deg2rad(cams[str(f)]['yaw']);A.append([s*np.cos(a),-np.sin(a)]);b.append(x-140-cams[str(f)]['shiftX'])
A=np.array(A);b=np.array(b)
# Least squares using only actual source pupil observations, no model points.
target=np.linalg.lstsq(A,b,rcond=None)[0];res=A@target-b
# Fixed source rays not exact camera truth. Require well-conditioned and
# coherent shared symmetric pupil target before doing this single candidate.
cameraCondition=float(np.linalg.cond(A))
assert cameraCondition<4 and np.max(abs(res))<3.2
def pix(p):
 return np.c_[p[:,0]/S,175-(p[:,1]-1.615)/S]
def pupil(p):
 P=np.asarray(p['P'],float);UV=np.asarray(p['UV'],float);F=np.asarray(p['F'],int)
 q=[]
 for tr in F:
  T=UV[tr]
  try:w=np.linalg.solve(np.vstack([T.T,np.ones(3)]),[.5,.4875,1])
  except np.linalg.LinAlgError:continue
  if w.min()>=-1e-7:q.append((tr,w,w@P[tr]))
 assert q
 return q[0]
def smooth(x):
 t=np.clip(x,0,1);return t*t*t*(10-15*t+6*t*t)
def rim_segments(lid):
 P=np.asarray(lid['P'],float);F=np.asarray(lid['F'],int);edges=defaultdict(list)
 for tr in F:
  for x,y in zip(tr,np.roll(tr,-1)):edges[tuple(sorted([int(x),int(y)]))].append((int(x),int(y)))
 pairs=[e for e,v in edges.items()if len(v)==1 and e[0]>=35]
 assert len(pairs)==39
 return pix(P)[np.asarray(pairs)]
def dist(p,segments):
 a,b=segments[:,0],segments[:,1];D=b-a;t=np.clip(((p[:,None]-a)*D).sum(2)/(D*D).sum(1),0,1)
 return np.linalg.norm(p[:,None]-(a+t[:,:,None]*D),axis=2).min(1)
# Source actual aperture corner depth estimate from prior independently
# calibrated source semantic tracks, not exact image contour depth.
outer=np.asarray(Pdata[1]['P'])[:35];u=pix(outer);X=u[:,0]
zInner=outer[X.argmin(),2]/S;zOuter=outer[X.argmax(),2]/S
dInner=zInner-camdata['depthFamiliesPxEstimate']['inner'];dOuter=zOuter-camdata['depthFamiliesPxEstimate']['outer']
assert 2<dInner<7 and 1<dOuter<6
# Shared smooth broad fixed periorbital carrier displacement, x/y unchanged.
# True front nose/center, posterior ear, forehead above and cheek/mouth below
# kept out of compact support. True 35-edge eye skin aperture follows actual
# depth targets at inner and outer corners; the whole surrounding physical
# transition is smooth (C2) rather than pushed isolated optic.
def broad(P):
 X,Y=pix(P).T;X=np.abs(X)
 w=smooth((X-11)/15)*smooth((95-X)/20)*smooth((Y-141)/26)*smooth((229-Y)/23)*smooth((P[:,2]/S-30)/26) # anterior-only; ear/back skin seam stays exactly fixed
 dd=dInner+(dOuter-dInner)*np.clip((X-28.5)/(72.5-28.5),0,1)
 return w*dd
segments=[rim_segments(Pdata[1]),rim_segments(Pdata[4])]
# Reconstruct the actual 41-point optical precursor before iris-region
# refinement. Source is our exact earlier same-surface extraction only.
origOpt=json.loads((D/'continuous-eyes-extracted-mesh.json').read_text())[1:]
coarse=[]
for j,part in enumerate(origOpt):
 P=np.asarray(part['P'],np.float32).astype(float);F=np.asarray(part['F'],int)
 E=defaultdict(list)
 for tr in F:
  for a,b in zip(tr,np.roll(tr,-1)):E[tuple(sorted([int(a),int(b)]))].append((a,b))
 pairs=[v[0]for e,v in E.items()if len(v)==1]
 X=pix(P);c=np.array([(45.5 if j==0 else -45.5),185.6]);X1=c+.968*(X-c)
 d=dist(X,X[np.asarray(pairs)])
 P1=P.copy();P1[:,0]=X1[:,0]*S;P1[:,1]=1.615+(175-X1[:,1])*S
 w=np.clip(d/9,0,1);P1[:,2]-=.00075;P1[:,2]+=.00035*w*w*(3-2*w)
 coarse.append((np.asarray(P1,np.float32).astype(float),F))
def cmap(A,j):
 P,F=coarse[j];xy=pix(P);X=pix(A);ids=[];weights=[]
 for a,z in zip(A,X):
  found=[]
  for tr in F:
   q=xy[tr];lo=q.min(0)-.001;hi=q.max(0)+.001
   if np.any(z<lo)or np.any(z>hi):continue
   w=np.linalg.solve(np.vstack([q.T,np.ones(3)]),np.r_[z,1])
   if w.min()>=-.001:found.append((np.linalg.norm(w@P[tr]-a),tr,w))
  assert found,('actual prior optical facet missing',a,j)
  dz,tr,w=min(found,key=lambda a:a[0]);assert dz<3e-7,('actual prior optical facet offset',dz)
  ids.append(tr);weights.append(w)
 return np.asarray(ids,int),np.asarray(weights,float)
depth=[];amp=[]
for j,k in enumerate([3,6]):
 tr,w,z=pupil(Pdata[k]);dd=float(dist(pix(z[None,:]),segments[j])[0]);dep=z[2]/S-target[1]
 ids,ww=cmap(z[None,:],j);P,F=coarse[j]
 bw=ww[0]@broad(P[ids[0]]);w2=ww[0]@smooth(dist(pix(P[ids[0]]),segments[j])/dd)
 assert w2>.45
 a=(dep-bw)/w2;assert 0<a<9
 depth.append(dd);amp.append(a)
am=float(np.mean(amp))
def displacement(P):
 return -S*broad(P)
coarseDelta=[]
for j,(P,_F)in enumerate(coarse):coarseDelta.append(-S*(broad(P)+am*smooth(dist(pix(P),segments[j])/depth[j])))
def deform(P,N,j):
 P=np.asarray(P,np.float32).astype(float);N=np.asarray(N,np.float32).astype(float)
 if j is None:
  d=displacement(P)
  h=1e-6;dx=np.array([h,0,0]);dy=np.array([0,h,0]);gx=(displacement(P+dx)-displacement(P-dx))/(2*h);gy=(displacement(P+dy)-displacement(P-dy))/(2*h)
 else:
  ids,w=cmap(P,j);CP,CF=coarse[j];d=(coarseDelta[j][ids]*w).sum(1)
  # Exact same deformed physical parent affine plane drives all resulting
  # subdivided facet positions. Derivative is actual 3D displacement gradient
  # on parent XY chart (not arbitrary fine sliver normals).
  q=CP[ids];uv=q[:,:,:2];v=coarseDelta[j][ids]
  J=np.linalg.solve(np.stack([uv[:,1]-uv[:,0],uv[:,2]-uv[:,0]],axis=1),np.stack([v[:,1]-v[:,0],v[:,2]-v[:,0]],axis=1)[:,:,None])[:,:,0]
  gx,gy=J.T
  # At the actual inner-lid shared boundary use exact analytic broad map
  # for bit-identical P and smooth normal attachment; extra delta=0 there.
  z=dist(pix(P),segments[j]);rim=z<1e-4
  d[rim]=displacement(P[rim])
  if rim.any():
   h=1e-6;dx=np.array([h,0,0]);dy=np.array([0,h,0]);gx[rim]=(displacement(P[rim]+dx)-displacement(P[rim]-dx))/(2*h);gy[rim]=(displacement(P[rim]+dy)-displacement(P[rim]-dy))/(2*h)
 new=P.copy();new[:,2]+=d
 out=N.copy();m=(d!=0)|(np.abs(gx)>1e-10)|(np.abs(gy)>1e-10)
 out[m,0]-=gx[m]*N[m,2];out[m,1]-=gy[m]*N[m,2];out[m]/=np.linalg.norm(out[m],axis=1)[:,None]
 return np.asarray(new,np.float32),np.asarray(out,np.float32)
# Actual old binary source remains exact. Only updated real P/N Float32
# accessors, no materials, iris UV, indices, node or fixed pigment changes.
def parse(a):
 l,t=struct.unpack_from('<II',a,12);assert t==0x4E4F534A;g=json.loads(a[20:20+l]);o=20+l;n,t=struct.unpack_from('<II',a,o);assert t==0x004E4942;return g,a[o+8:o+8+n]
g,ob=parse(raw);buf=bytearray(ob)
def acc(i):
 x=g['accessors'][i];v=g['bufferViews'][x['bufferView']];c={'VEC3':3,'SCALAR':1,'VEC2':2}[x['type']];dt=np.dtype({5126:'<f4',5123:'<u2',5125:'<u4',5121:'u1'}[x['componentType']]);off=v.get('byteOffset',0)+x.get('byteOffset',0);stride=v.get('byteStride',c*dt.itemsize)
 return np.ndarray((x['count'],c),dtype=dt,buffer=buf,offset=off,strides=(stride,dt.itemsize))
rows=[];newparts=[];allface=[]
for k,p in enumerate(Pdata):
 pr=g['meshes'][k]['primitives'][0];a=pr['attributes'];P=acc(a['POSITION']).copy();N=acc(a['NORMAL']).copy();I=acc(pr['indices']).reshape(-1,3).astype(int)
 assert np.array_equal(P,np.asarray(p['P'],np.float32))and np.array_equal(N,np.asarray(p['N'],np.float32))and np.array_equal(I,p['F'])
 if k in (7,8,9,10):P1,N1=P,N # exact attached ears, mouth, neck untouched except skin field elsewhere
 else:
  j=0 if k in (2,3)else 1 if k in (5,6)else None
  P1,N1=deform(P,N,j)
 # Ear/mouth shared skin boundaries exactly fixed by compact support; verify
 # entire joined physical assembly later. Preserve old pigment UV/color.
 changed=np.any(P1!=P,axis=1)
 if changed.any():
  acc(a['POSITION'])[:]=P1;acc(a['NORMAL'])[:]=N1
  # glTF published accessor extents reflect actual updated P only.
  x=g['accessors'][a['POSITION']];x['min']=P1.min(0).tolist();x['max']=P1.max(0).tolist()
  x=g['accessors'][a['NORMAL']]
  if 'min'in x:x['min']=N1.min(0).tolist()
  if 'max'in x:x['max']=N1.max(0).tolist()
 Q=P.astype(float)[I];R=P1.astype(float)[I];n=np.cross(Q[:,1]-Q[:,0],Q[:,2]-Q[:,0]);m=np.cross(R[:,1]-R[:,0],R[:,2]-R[:,0]);an=np.linalg.norm(n,axis=1);am1=np.linalg.norm(m,axis=1)
 dot=(n*m).sum(1)/(an*am1);assert am1.min()>1e-12
 rows.append({'name':p['name'],'changedPositions':int(changed.sum()),'changedNormals':int(np.any(N1!=N,axis=1).sum()),'maxMoveMm':float(np.linalg.norm(P1.astype(float)-P.astype(float),axis=1).max()*1000),'minFacetDotOldNew':float(dot.min()),'minAreaRatio':float((am1/an).min())})
 pp=copy.deepcopy(p);pp['P']=P1.tolist();pp['N']=N1.tolist();newparts.append(pp)
# Exact fixed pigment reattachment: linear z-clearance constraints at every
# convex projected overlap polygon corner against real deformed front-facing
# physical triangles. No camera changes; same skin world XY chart / pigment
# topology and x/y. Positive minimal adjustment only, constrained maximum.
host=[]
for p in newparts[:11]:
 A=np.asarray(p['P'],float);F=np.asarray(p['F'],int)
 for tr in F:
  q=A[tr];xy=pix(q)
  if area(xy)>=-1e-7 or q[:,2].mean()<.025:continue
  host.append((xy,q[:,2]))
reattach=[];pigmentInfeasible=False
for k in (11,12,13,14):
 p=newparts[k];A=np.asarray(p['P'],np.float32).astype(float);F=np.asarray(p['F'],int);m=len(A);XY=pix(A);cs=[];ds=[]
 for tr in F:
  T=XY[tr];lo=T.min(0);hi=T.max(0)
  for q,hz in host:
   if np.any(q.max(0)<lo)or np.any(q.min(0)>hi):continue
   Q=clip(ccwpoly(T),ccwpoly(q))
   if len(Q)<3 or area(Q)<1e-7:continue
   for z in Q:
    wp=np.linalg.solve(np.vstack([T.T,np.ones(3)]),np.r_[z,1]);wh=np.linalg.solve(np.vstack([q.T,np.ones(3)]),np.r_[z,1])
    gap=wp@A[tr,2]-wh@hz
    # Ignore far behind physical surfaces; only constraints close enough
    # to the actual fixed surface pigment matter. For negatives, strict
    # enforce actual physical separation in front regardless.
    if gap>=.00013:continue
    coeff=np.zeros(m);coeff[tr]=wp;cs.append(-coeff);ds.append(gap-.00013)
 if cs:
  lp=linprog(np.ones(m),A_ub=np.asarray(cs),b_ub=np.asarray(ds),bounds=(0,.0014),method='highs')
  if not lp.success:
   pigmentInfeasible=True
   reattach.append({'part':k,'constraints':len(cs),'infeasibleWithinMaxLiftMm':1.4,'maxPointwiseNecessaryLiftLowerBoundMm':-1000*min(ds),'status':lp.message})
   continue
  A[:,2]+=lp.x
  A=np.asarray(A,np.float32);p['P']=A.tolist()
  pr=g['meshes'][k]['primitives'][0];i=pr['attributes']['POSITION'];acc(i)[:]=A;g['accessors'][i]['min']=A.min(0).tolist();g['accessors'][i]['max']=A.max(0).tolist()
  rows[k]['actualAttachmentAdditionalLiftMaxMm']=float(lp.x.max()*1000)
  rows[k]['actualAttachmentConstraintCount']=len(cs)
  prior=np.asarray(Pdata[k]['P'],float);q0=prior[F];q1=A.astype(float)[F];N0=np.cross(q0[:,1]-q0[:,0],q0[:,2]-q0[:,0]);N1=np.cross(q1[:,1]-q1[:,0],q1[:,2]-q1[:,0]);a0=np.linalg.norm(N0,axis=1);a1=np.linalg.norm(N1,axis=1)
  rows[k]['minFacetDotOldNew']=float(((N0*N1).sum(1)/(a0*a1)).min());rows[k]['minAreaRatio']=float((a1/a0).min());rows[k]['maxMoveMm']=float(np.linalg.norm(A-prior,axis=1).max()*1000)
 reattach.append({'part':k,'constraints':len(cs),'maxLiftMm':rows[k].get('actualAttachmentAdditionalLiftMaxMm',0.)})
def weld(parts):
 K={};P=[];F=[]
 for p in parts:
  ids=[]
  for v in np.asarray(p['P'],np.float32):
   key=tuple(v)
   if key not in K:K[key]=len(P);P.append(v.tolist())
   ids.append(K[key])
  F.extend([[ids[a]for a in q]for q in p['F']])
 return np.asarray(P,float),np.asarray(F,int)
P,I=weld(newparts[:11]);Pall,Iall=weld(newparts)
ed=defaultdict(list)
for f in I:
 for x,y in zip(f,np.roll(f,-1)):ed[tuple(sorted([int(x),int(y)]))].append((int(x),int(y)))
assert all(len(v)<=2 and(len(v)!=2 or v[0]==v[1][::-1])for v in ed.values())
assert sum(len(v)==1 for v in ed.values())==30
st=exact(P,I,np.ones(len(I),bool));sta=exact(Pall,Iall,np.ones(len(Iall),bool))
def project(q,f):
 x,y,z=q;aa=np.deg2rad(cams[str(f)]['yaw']);return np.array([140+cams[str(f)]['shiftX']+(x*np.cos(aa)-z*np.sin(aa))/S,175-(y-1.615)/S])
before={};after={}
for s,k in [(1,3),(-1,6)]:
 before[s]=pupil(Pdata[k])[2];after[s]=pupil(newparts[k])[2]
reports=[]
for f,s,x,y in obs:
 u=project(before[s],f);v=project(after[s],f);reports.append({'frame':f,'side':s,'sourcePx':[x,y],'oldPupilPx':u.tolist(),'newPupilPx':v.tolist(),'oldDxPx':float(u[0]-x),'newDxPx':float(v[0]-x)})
def seam_dihedral(parts):
 vertices=[];idx=[];K={};fparts=[]
 for i,p in enumerate(parts):
  ids=[]
  for v in np.asarray(p['P'],np.float32):
   key=tuple(v)
   if key not in K:K[key]=len(vertices);vertices.append(v.tolist())
   ids.append(K[key])
  for tr in p['F']:idx.append([ids[t]for t in tr]);fparts.append(i)
 X=np.asarray(vertices,float);I=np.asarray(idx,int);q=X[I];n=np.cross(q[:,1]-q[:,0],q[:,2]-q[:,0]);n/=np.linalg.norm(n,axis=1)[:,None];E=defaultdict(list)
 for i,tr in enumerate(I):
  for a,b in zip(tr,np.roll(tr,-1)):E[tuple(sorted([int(a),int(b)]))].append(i)
 groups=defaultdict(list)
 for e,z in E.items():
  if len(z)!=2:continue
  a,b=z;i,j=sorted([fparts[a],fparts[b]])
  if i==0 and j in (1,4):key='skin_outer_lid_rim'
  elif (i,j) in ((1,2),(1,3),(4,5),(4,6)):key='inner_lid_optics_rim'
  elif (i,j) in ((2,3),(5,6)):key='iris_sclera_partition'
  elif i==j and i in (1,4):key='lid_interior_band'
  elif i==j and i in (2,3,5,6):key='optical_interior'
  else:continue
  groups[key].append(float(np.degrees(np.arccos(np.clip(n[a]@n[b],-1,1)))))
 return {k:{'edges':len(v),'p95':float(np.quantile(v,.95)),'max':max(v)}for k,v in groups.items()}
# Report the actual dirty physical candidate even if a gate fails, never
# export / visually promote a physically invalid candidate.
r={'scope':'One actual source-informed localized true 3D periorbital depth shift and optical recess; source manually observed landmarks with common approximate cameras and same physical eye apertures, no hidden truth or per-view fit. Art not yet assessed.',
'oldGlbSha256':hashlib.sha256(raw).hexdigest(),'sourcePupilSymmetricXandZPx':target.tolist(),'sourcePupilResidualXpx':res.tolist(),'sourcePupilCondition':cameraCondition,
'innerOuterCarrierDepthDeltaPx':[float(dInner),float(dOuter)],'actualExtraOpticalRecessPx':am,'opticalTransfer':'actual original coarse 41V45T per eye before exact iris/sclera cut; same affine physical parent facets','fixedPigmentReattachment':reattach,'sourcePupilObs':reports,
'oldNewPupilZpx':[[float(before[s][2]/S),float(after[s][2]/S)]for s in (1,-1)],'oldNewMeanAbsPupilDxPx':[float(np.mean(np.abs([q['oldDxPx']for q in reports]))),float(np.mean(np.abs([q['newDxPx']for q in reports])))],
'physicalWeldedV':len(P),'physicalT':len(I),'physicalBoundary':30,'pigmentInfeasible':pigmentInfeasible,'oldPhysicalDihedral':seam_dihedral(Pdata[:11]),'newPhysicalDihedral':seam_dihedral(newparts[:11]),'strictPhysicalPairs':st.tolist(),'strictAllPairs':sta.tolist(),'parts':rows}
(D/(out+'-receipt.json')).write_text(json.dumps(r,indent=2)+'\n');(D/(out+'-mesh.json')).write_text(json.dumps(newparts,indent=2)+'\n')
print({k:v for k,v in r.items()if k not in ('sourcePupilObs','parts','strictPhysicalPairs','strictAllPairs')});print('strict',len(st),len(sta),'minimum physical dot',min(x['minFacetDotOldNew']for x in rows))
physicalPass=len(st)==0 and min(x['minFacetDotOldNew']for x in rows[:11])>=.15 and min(x['minAreaRatio']for x in rows[:11])>=.10
fullPass=physicalPass and not pigmentInfeasible and len(sta)==0 and min(x['minFacetDotOldNew']for x in rows)>=.15 and min(x['minAreaRatio']for x in rows)>=.10
if not physicalPass:raise SystemExit('REJECT physical-only gate: no diagnostic GLB')
if not fullPass:
 # Diagnostic view only: omit original four imperfect appearance meshes from
 # the scene root, no claim full model/export; actual physical P/N/I kept.
 rootnode=g['scenes'][0]['nodes'][0];children=g['nodes'][rootnode]['children'];g['nodes'][rootnode]['children']=[i for i in children if g['nodes'][i].get('mesh',-1)<11]
 out=out+'-physical-only'
 print('Physical-only diagnostic: pigment attachment rejected; no full GLB')

j=json.dumps(g,separators=(',',':')).encode();j+=b' '*((-len(j))%4)
new=struct.pack('<4sII',b'glTF',2,12+8+len(j)+8+len(buf))+struct.pack('<II',len(j),0x4E4F534A)+j+struct.pack('<II',len(buf),0x004E4942)+buf
(D/(out+'.glb')).write_bytes(new);print('actual GLB',hashlib.sha256(new).hexdigest())
