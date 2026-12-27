"""Posthoc numeric representation and source planarity verification.
The fit is frozen. No further source/held feedback changes fitted parameters.
"""
from pathlib import Path
import os
import json,struct,hashlib,sys
import numpy as np
from collections import defaultdict
D=Path(__file__).parent
pref=json.loads((D/'optical-visible-prefit.json').read_text());rr=json.loads((D/'private-optical-visible-results.json').read_text())
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert rr['prefitSHA']==sha(D/'optical-visible-prefit.json')
sys.path.insert(0,os.path.join(os.environ['ANIMAKER_Q2_REPO'],'base/qa'))
from strict_crossing_gate import exact
def read(path):
 b=path.read_bytes();n=struct.unpack_from('<I',b,12)[0];j=json.loads(b[20:20+n]);buf=b[28+n:]
 def get(i,d,cols):
  m=j['accessors'][i];v=j['bufferViews'][m['bufferView']];return np.frombuffer(buf,dtype=d,count=m['count']*cols,offset=v.get('byteOffset',0)+m.get('byteOffset',0)).reshape(-1,cols)
 p=get(0,'<f4',3).astype(float);t=get(2,'<u4',1).reshape(-1,3).astype(int)
 return p,t
def gate(p,t):
 E=defaultdict(list)
 for tri in t:
  for a,b in zip(tri,np.roll(tri,-1)):E[tuple(sorted((a,b)))].append((a,b))
 deg=defaultdict(list)
 for a,b in [k for k,v in E.items()if len(v)==1]:deg[a].append(b);deg[b].append(a)
 left=set(deg);loops=0
 while left:
  todo=[left.pop()];loops+=1
  while todo:
   for q in deg[todo.pop()]:
    if q in left:left.remove(q);todo.append(q)
 ar=.5*np.linalg.norm(np.cross(p[t[:,1]]-p[t[:,0]],p[t[:,2]]-p[t[:,0]]),axis=1)
 return {'vertices':len(p),'triangles':len(t),'orphanVertices':len(p)-len(np.unique(t)),'boundaryLoops':loops,'boundaryNonDegree2':sum(len(v)!=2 for v in deg.values()),'sameWinding':sum(len(v)==2 and v[0]==v[1]for v in E.values()),'nonmanifold':sum(len(v)>2 for v in E.values()),'strictSelf':len(exact(p,t,np.ones(len(t),bool))),'minAreaM2':float(ar.min())}
# Candidate source geometry only: coarse planar representation uses original
# pre-subdivision boundary and exact original ear triangles, recovered from
# the frozen shape's known four-child indexing. No source game mesh.
coarseY=[];cs=[]
for i,v in enumerate(pref['candidates']['plane']):
 n=pref['frontChart'][str(i)]['frontMesh']['simplifiedBoundaryVertices']
 pp=np.c_[v['frontXY'],v['z']];t=np.array(v['faces'])
 groups=t.reshape(-1,4,3);tt=np.c_[groups[:,0,0],groups[:,1,1],groups[:,2,1]]
 assert np.max(tt)<n and len(tt)==n-2
 a=pp[t[:,1]]-pp[t[:,0]];b=pp[t[:,2]]-pp[t[:,0]]
 A=.5*np.linalg.norm(np.cross(a,b),axis=1).sum()
 aa=pp[tt[:,1]]-pp[tt[:,0]];bb=pp[tt[:,2]]-pp[tt[:,0]]
 B=.5*np.linalg.norm(np.cross(aa,bb),axis=1).sum()
 assert abs(A-B)<1e-7
 coarseY.append((pp[:n],tt));cs.append({'kept':n,'tris':len(tt),'planarAreaDifferencePx2':float(A-B)})
# Export and real 3D/held evaluation only after representation defined.
src=Path(__file__).with_name('visible_hull.py').read_text().split('# Validate raster and camera')[0]
exec(src,globals())
out={'prefitSHA':rr['prefitSHA'],'sourceActualFacePartOnly':[],'candidateReadback':{},'coarseRepresentation':{}}
for name,r in rr['models'].items():
 pth=D/f'optical-visible-{name}-combined.glb';assert sha(pth)==r['sha'];p,t=read(pth)
 out['candidateReadback'][name]={'sha':sha(pth),**gate(p,t)}
# Actual source planarity and parameter error, ONLY postfit. Classify source
# triangles per original actual x half; this is not used in optical fit.
T4=I[Part==4]
sourcex=P[T4].mean(1)[:,0];split=0
for i,v in enumerate(pref['candidates']['plane']):
 g=T4[sourcex<split]if i==0 else T4[sourcex>=split]
 points=P[np.unique(g)]
 m=pref['frontChart'][str(i)]['plane'];c=np.array(m['sourceXYCenterPx']);r=np.array(m['sourceXYHalfExtentsPx']);d=np.array(m['coefficientsPx']);a=(points[:,:2]-c)/r
 A=np.c_[np.ones(len(points)),a];truth,_,_,_=np.linalg.lstsq(A,points[:,2],rcond=None)
 pred=A@d+m['genericPriorZPx'];zerr=points[:,2]-pred;res=points[:,2]-A@truth
 N=lambda q:np.array([-q[1]/r[0],-q[2]/r[1],1.])
 dot=np.dot(N(truth)/np.linalg.norm(N(truth)),N(d)/np.linalg.norm(N(d)));ang=float(np.degrees(np.arccos(np.clip(dot,-1,1))))
 out['sourceActualFacePartOnly'].append({'side':i,'actualSourceTriangles':len(g),'uniqueVertexCount':len(points),'posthocSourcePlaneMaxResidualMm':float(np.max(abs(res))/scale*1000),'fittedPlaneVsSourceVertexMeanZErrorMm':float(np.mean(abs(zerr))/scale*1000),'fittedPlaneVsSourceNormalDegrees':ang})
cp=[];ct=[];offset=0
for i,(p,t)in enumerate(coarseY):
 p,t,h=glb_roundtrip(D/f'optical-visible-plane-coarse-{i}.glb',p,t,scale)
 cp.append(p);ct.append(t+offset);offset+=len(p);cs[i]['sha']=h
p,t,h=glb_roundtrip(D/'optical-visible-plane-coarse-combined.glb',np.vstack(cp),np.vstack(ct),scale)
f0,t0=read(D/'optical-visible-plane-combined.glb');f0=f0*np.array([1,-1,1])*scale;t0=t0[:,[0,2,1]]
views=[load(q)for k in ['held_yaw','held_elevation']for q in receipt['groups'][k]['face_bare']]
rows=[]
for r in views:
 z=zrender(p,t,r['yaw'],r['pitch']);z0=zrender(f0,t0,r['yaw'],r['pitch']);both=np.isfinite(z)&np.isfinite(z0);xor=(np.isfinite(z)^np.isfinite(z0)).sum()
 rows.append(dict(yaw=r['yaw'],pitch=r['pitch'],projectedMaskXor=int(xor),maxCommonDepthDifferenceMm=float(np.max(abs(z[both]-z0[both]))/scale*1000) if both.any()else None))
out['coarseRepresentation']={'scope':'Same fitted planes, same exact front polygon, coarser triangulation only, no refit, no source mesh copied. Re-render actual held orthographic pure patch only, scene visibility would stay same except numerical boundary.','individual':cs,'combinedSHA':h,'actualGate':gate(p/scale,t),'perHeld':rows}
path=D/'optical-plane-independent-readback.json';path.write_text(json.dumps(out,indent=2,allow_nan=False));print(json.dumps(out,indent=2),flush=True);print('SHA',sha(path))
