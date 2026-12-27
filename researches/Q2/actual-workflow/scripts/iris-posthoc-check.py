"""Postfit source shape family diagnosis and actual neighbor gates.
Explicit true-front-depth oracle class bound, never the 2D model result.
"""
from pathlib import Path
import os
import json,hashlib,struct,ast,sys
import numpy as np
from collections import defaultdict
from scipy.optimize import lsq_linear
D=Path(__file__).parent
# Import only evaluation helpers and original geometry AFTER frozen result exists.
fp=D/'iris-support-prefit.json';pref=json.loads(fp.read_text());r0=json.loads((D/'private-iris-support-results.json').read_text())
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert r0['prefitSHA']==sha(fp)
src=Path(__file__).with_name('visible_hull.py').read_text().split('# Validate raster and camera')[0]
exec(src,globals())
Base=R;iso=R/'isolated_iris60_private';rec=json.loads((iso/'camera-receipt.json').read_text())
sy=Path(__file__).with_name('iris_support_fit.py').read_text()
for name in ['xy_basis','compare','summarize']:
 f=next(q for q in ast.parse(sy).body if isinstance(q,ast.FunctionDef)and q.name==name)
 exec(compile(ast.Module(body=[f],type_ignores=[]),'<pure helper>', 'exec'),globals())
sys.path.insert(0,os.path.join(os.environ['ANIMAKER_Q2_REPO'],'base/qa'))
from strict_crossing_gate import exact,cross_exact
fi=np.flatnonzero(Part==5);F=I[fi];ids=np.unique(F);_,iv=np.unique(np.rint(raw['P'][ids]*1e7).astype(np.int64),axis=0,return_inverse=True);L=dict(zip(ids,iv));W=np.array([[L[q]for q in t0]for t0 in F]);C=defaultdict(list)
for j,t0 in enumerate(W):
 for q in t0:C[q].append(j)
left=set(range(len(F)));G=[]
while left:
 todo=[left.pop()];g=[]
 while todo:
  j=todo.pop();g.append(j)
  for q in W[j]:
   for k in C[q]:
    if k in left:left.remove(k);todo.append(k)
 if len(g)==60:G.append(fi[g])
assert len(G)==2
G=sorted(G,key=lambda g:P[I[g]].mean(1)[:,0].mean());exc=np.concatenate(G);other=I[(Part<=6)&~np.isin(np.arange(len(I)),exc)]
names=['world_x_negative','world_x_positive'];front=next(q for q in rec['views']['fit']if q['yaw_deg']==0)
out={'scope':'POSTFIT known source true depth class bound and static geometry readback. It is oracle ONLY, not the 2D reconstruction. No held data changes original fit, no model class sweep. Original source surroundings are used for evaluation only. No game asset distribution.',
 'frozen2DModelSHA':sha(fp),'actualSource':[],'actualCandidateGeometry':{},'oracleClass':{}}
def mesh(path):
 b=path.read_bytes();n=struct.unpack_from('<I',b,12)[0];j=json.loads(b[20:20+n]);bb=b[28+n:]
 def a(k):
  x=j['accessors'][k];v=j['bufferViews'][x['bufferView']];dt=np.dtype({5126:'<f4',5125:'<u4'}[x['componentType']]);nc={'VEC3':3,'SCALAR':1}[x['type']]
  return np.ndarray((x['count'],nc),dt,bb,v.get('byteOffset',0)+x.get('byteOffset',0))
 p=a(0).astype(float)*scale;p[:,1]*=-1;return p,a(2).reshape(-1,3)[:,[0,2,1]]
def gate(p,t):
 E=defaultdict(list)
 for f in t:
  for a,b in zip(f,np.roll(f,-1)):E[tuple(sorted((a,b)))].append((a,b))
 deg=defaultdict(list)
 for a,b in [k for k,v in E.items()if len(v)==1]:deg[a].append(b);deg[b].append(a)
 left=set(deg);loops=0
 while left:
  todo=[left.pop()];loops+=1
  while todo:
   for q in deg[todo.pop()]:
    if q in left:left.remove(q);todo.append(q)
 A=.5*np.linalg.norm(np.cross(p[t[:,1]]-p[t[:,0]],p[t[:,2]]-p[t[:,0]]),axis=1)
 return {'vertices':len(p),'triangles':len(t),'orphans':len(p)-len(np.unique(t)),'boundaryLoops':loops,'boundaryNonDegree2':sum(len(v)!=2 for v in deg.values()),'sameWinding':sum(len(v)==2 and v[0]==v[1]for v in E.values()),'nonmanifold':sum(len(v)>2 for v in E.values()),'strictSelf':len(exact(p/scale,t,np.ones(len(t),bool))),'minAreaM2':float(A.min()/scale**2),'strictOtherOriginalFaceLayers':len(cross_exact(p/scale,t,P/scale,other))}
for i,g in enumerate(G):
 f=I[g];n=np.cross(P[f[:,1]]-P[f[:,0]],P[f[:,2]]-P[f[:,0]])
 p=P[np.unique(f)];u,s,vt=np.linalg.svd(p-p.mean(0),full_matrices=False);res=np.abs((p-p.mean(0))@vt[-1])/scale*1000
 # Source actual visible triangle IDs seen per camera in isolated renderer
 # receipt; orientation counts alone are not inferred visibility.
 actual={'side':i,'originalTriangles':len(f),'sourcePlanePCAResidualMeanMm':float(res.mean()),'sourcePlanePCAResidualMaxMm':float(res.max()),
         'sourceTrianglesFacingFront':int((n[:,2]>0).sum()),'sourceTrianglesNonFacingFront':int((n[:,2]<=0).sum()),
         'actualVisibleFrontTriangleIDsCount':front['instances'][names[i]]['visible_unique_triangles'],
         'isolatedSourceHeldPixels':[(q['yaw_deg'],q['elevation_deg'],q['instances'][names[i]]['mask_area'])for q in rec['views']['held_evaluation_only']],
         'sourceStrictOtherOriginalFaceLayers':len(cross_exact(P/scale,f,P/scale,other))}
 out['actualSource'].append(actual)
for model,m in r0['models'].items():
 parts=[mesh(D/f'iris-{model}-{i}.glb')for i in [0,1]]
 out['actualCandidateGeometry'][model]={'parts':[{'sha':m['parts'][i]['sha'],**gate(p,t)}for i,(p,t)in enumerate(parts)],'mutualStrict':len(cross_exact(parts[0][0]/scale,parts[0][1],parts[1][0]/scale,parts[1][1]))}
# Candidate surface model true front depth oracle uses identical physical
# triangle mesh and feature map, no source mesh copied or backfaces added.
models={'oracle-plane':[],'oracle-ellipsoid-cap':[]}
for i,k in enumerate(names):
 c=np.array(pref['reports'][str(i)]['centerPx']);rad=np.array(pref['reports'][str(i)]['radiiPx']);zprior=pref['reports'][str(i)]['planeInitOnly45']['genericPriorZPx']
 q=pref['candidates']['flat'][i];p=np.array(q['frontXY']);t=np.array(q['faces'])
 f=front['instances'][k]['evaluation_only_depth_id'];assert sha(iso/f['path'])==f['sha256']
 Z=np.asarray(np.load(iso/f['path'])['depth'],float)*scale
 yy,xx=np.nonzero(np.isfinite(Z));pts=np.c_[xx+.5-320,yy+.5-320]
 # Actual candidate triangle barycentrics for front visible true samples.
 membership=np.full(len(pts),-1);weights=np.zeros((len(pts),3))
 for j,f0 in enumerate(t):
  A,B,C=p[f0];u=B-A;v=C-A;w=pts-A;den=u[0]*v[1]-u[1]*v[0]
  a=(w[:,0]*v[1]-w[:,1]*v[0])/den;b=(u[0]*w[:,1]-u[1]*w[:,0])/den
  ok=(membership<0)&(a>=-1e-8)&(b>=-1e-8)&(a+b<=1+1e-8);membership[ok]=j;weights[ok]=np.c_[1-a[ok]-b[ok],a[ok],b[ok]]
 valid=membership>=0;actual=Z[yy[valid],xx[valid]]
 for name,cap in [('oracle-plane',False),('oracle-ellipsoid-cap',True)]:
  W=xy_basis(p,c,rad,cap);X=np.einsum('ij,ijk->ik',weights[valid],W[t[membership[valid]]])
  bounds=np.array([240.,60.,60.]+([float(min(rad))]if cap else []));sol=lsq_linear(X,actual-zprior,bounds=(-bounds,bounds),tol=1e-10,max_iter=200)
  assert sol.success;z=zprior+W@sol.x
  pp,tt,h=glb_roundtrip(D/f'iris-{name}-{i}.glb',np.c_[p,z],t,scale)
  models[name].append((pp,tt,dict(sha=h,fitTrueFrontPixels=len(actual),actualFrontTruthPixels=len(pts),oracleFitDepthMAEMm=float(np.mean(abs(X@sol.x+zprior-actual))/scale*1000),coefficientsPx=sol.x.tolist())))
# Held masks, only in this posthoc class diagnosis.
orig=receipt['groups']['held_yaw']['face_bare']+receipt['groups']['held_elevation']['face_bare'];views=[]
for q in rec['views']['held_evaluation_only']:
 a=q['yaw_deg'];b=q['elevation_deg'];gt=[];depth=[]
 for k in names:
  f=q['instances'][k]['observation_mask'];dep=q['instances'][k]['evaluation_only_depth_id'];assert sha(iso/f['path'])==f['sha256']and sha(iso/dep['path'])==dep['sha256']
  m=np.array(Image.open(iso/f['path']).convert('L'))>127;z=np.asarray(np.load(iso/dep['path'])['depth'],float)*scale;gt.append(m);depth.append(z)
 oo=next(x for x in orig if x['yaw_deg']==a and x['elevation_deg']==b);truth=load(oo);idp=np.load(Base/oo['files']['visible']['path'])['triangle_id'];sc=np.isin(idp,exc);oc=zrender(P,other,a,b)
 views.append(dict(yaw=a,pitch=b,m=gt,depth=depth,sceneMask=sc,sceneDepth=truth['depth'],occlusion=oc))
for name,v in models.items():
 p=np.vstack([q[0]for q in v]);t=np.vstack([v[0][1],v[1][1]+len(v[0][0])]);ri=[];rs=[];di=[];ds=[]
 for q in views:
  a=q['yaw'];b=q['pitch']
  for i in [0,1]:
   x,y=compare(v[i][0],v[i][1],q['m'][i],q['depth'][i],np.full((640,640),np.nan),a,b);x['side']=i;ri.append(x);di.extend(y)
  x,y=compare(p,t,q['sceneMask'],q['sceneDepth'],q['occlusion'],a,b);rs.append(x);ds.extend(y)
 out['oracleClass'][name]={'parts':[dict(**x[2],geometry=gate(x[0],x[1]))for x in v],'heldIsolated':summarize(ri,di),'heldScene':summarize(rs,ds)}
 print(name,out['oracleClass'][name]['parts'],out['oracleClass'][name]['heldIsolated']['summary'],out['oracleClass'][name]['heldScene']['summary'],flush=True)
f=D/'iris-posthoc-geometry-oracle-receipt.json';f.write_text(json.dumps(out,indent=2,allow_nan=False));print('receipt',sha(f))
