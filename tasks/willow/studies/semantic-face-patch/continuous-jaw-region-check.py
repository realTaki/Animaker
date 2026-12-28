"""Independent actual stored GLB geometry silhouette regions and tangent gate.
Three immutable candidates. Decode real Float32 POSITION/indices from active
physical components, no fitting or reference resampling. Compare source
observed moving contour polylines in each same visible region. Source is
imperfect AI image sequence, no true 3D ground truth.
"""
import os
from pathlib import Path
import struct,json,hashlib,numpy as np
from PIL import Image
D=Path(os.environ.get('ANIMAKE_WILLOW_STUDY_DIR',str(Path(__file__).resolve().parents[4]/'dist/face-semantic-study')));S=.414/350
frames=[0,50,80,140,190,210];cams=json.loads((D/'continuous-base-source-observations.json').read_text())['camera']
names=['continuous-broad-orbit-full','continuous-jaw-meridians','continuous-jaw-coupled'];Y=np.arange(244,324,dtype=float)
def read(stem):
 raw=(D/(stem+'.glb')).read_bytes();n,t=struct.unpack_from('<II',raw,12);assert t==0x4E4F534A;g=json.loads(raw[20:20+n]);b=raw[28+n:]
 def acc(i):
  a=g['accessors'][i];v=g['bufferViews'][a['bufferView']];n={'VEC3':3,'SCALAR':1}[a['type']];dt=np.dtype({5126:'<f4',5123:'<u2',5125:'<u4'}[a['componentType']]);s=v.get('byteOffset',0)+a.get('byteOffset',0);return np.ndarray((a['count'],n),dtype=dt,buffer=b,offset=s,strides=(v.get('byteStride',n*dt.itemsize),dt.itemsize))
 r=g['scenes'][g.get('scene',0)]['nodes'];mesh=[]
 def visit(i):
  node=g['nodes'][i];assert all(k not in node for k in ('matrix','rotation','scale','translation'))
  if 'mesh'in node:
   k=node['mesh']
   if k<11:
    p=g['meshes'][k]['primitives'][0];mesh.append((k,acc(p['attributes']['POSITION']).astype(float),acc(p['indices']).astype(int).reshape(-1,3)))
  for j in node.get('children',[]):visit(j)
 for i in r:visit(i)
 assert [q[0]for q in mesh]==list(range(11))
 Q=[];E=[];o=0
 for i,P,F in mesh:
  Q.append(P);E.extend(tuple(sorted((a+o,c+o)))for f in F for a,c in zip(f,np.roll(f,-1)));o+=len(P)
 return hashlib.sha256(raw).hexdigest(),np.vstack(Q),np.asarray(sorted(set(E)),int)
def outline(P,E,f):
 y=175-(P[:,1]-1.615)/S;a=np.deg2rad(cams[str(f)]['yaw']);u=140+cams[str(f)]['shiftX']+(P[:,0]*np.cos(a)-P[:,2]*np.sin(a))/S
 t0,t1=E.T;ya,yb=y[t0],y[t1];den=yb-ya;ok=(Y[:,None]>=np.minimum(ya,yb)-1e-10)&(Y[:,None]<=np.maximum(ya,yb)+1e-10)&(abs(den)>1e-12)
 t=(Y[:,None]-ya)/np.where(abs(den)>1e-12,den,1);U=u[t0]+t*(u[t1]-u[t0])
 return np.c_[np.where(ok,U,np.inf).min(1),np.where(ok,U,-np.inf).max(1)]
def ds(P,Q):
 # Distances between true observed and model segments with same region
 # boundaries. Report tangent failures explicitly, don't drop silent points.
 A,B=Q[:-1],Q[1:];d=B-A;qq=P[1:]-P[:-1];c=(P[1:]+P[:-1])/2
 unit=qq/np.linalg.norm(qq,axis=1)[:,None];u=d/np.linalg.norm(d,axis=1)[:,None]
 w=np.clip(((c[:,None]-A)*d).sum(2)/(d*d).sum(1),0,1)
 D=np.linalg.norm(c[:,None]-A-w[:,:,None]*d,axis=2);angle=np.degrees(np.arccos(np.clip(unit@u.T,-1,1)))
 j=D.argmin(1);dist=D[np.arange(len(j)),j];ang=angle[np.arange(len(j)),j]
 eligible=(angle<=35)&(D<=6);e=np.where(eligible,D,np.inf).min(1);good=np.isfinite(e)
 return {'nearestDistance':dist.tolist(),'nearestTangentDeg':ang.tolist(),'compatibleDistance':e[good].tolist(),'totalSegments':len(j),'compatibleSegments':int(good.sum())}
def region(A,B,lo,hi,k):
 m=(Y>=lo)&(Y<=hi);p=np.c_[A[m,k],Y[m]];q=np.c_[B[m,k],Y[m]];a=ds(p,q);b=ds(q,p)
 d=np.r_[a['nearestDistance'],b['nearestDistance']];t=np.r_[a['nearestTangentDeg'],b['nearestTangentDeg']];e=a['compatibleDistance']+b['compatibleDistance']
 return {'meanDistancePx':float(d.mean()),'p95DistancePx':float(np.quantile(d,.95)),'nearestTangentP95Deg':float(np.quantile(t,.95)),'nearestTangentMeanDeg':float(t.mean()),'within35DegAnd6Px':[a['compatibleSegments']+b['compatibleSegments'],a['totalSegments']+b['totalSegments']],'compatibleMeanDistancePx':float(np.mean(e))if e else None}
def turn(m,k):
 # Most nearly horizontal source/model visible transition from chin floor
 # into anterior throat in selected level-profile images; not same 3D point.
 use=(Y[:-1]>=278)&(Y[:-1]<294);u=m[:,k];j=np.flatnonzero(use)[np.argmax(abs(np.diff(u)[use]))]
 return {'segmentFromXY':[float(u[j]),float(Y[j])],'segmentToXY':[float(u[j+1]),float(Y[j+1])],'horizontalRunPx':float(abs(u[j+1]-u[j])),'transitionMidY':float(Y[j]+.5)}
sources={};mat={}
for f in frames:
 m=np.asarray(Image.open(D/f'base-source-mask-f{f}.png'))>128
 aq=np.array([[np.flatnonzero(m[int(y)]).min(),np.flatnonzero(m[int(y)]).max()+1.]for y in Y]);sources[f]=aq
out={}
for name in names:
 sha,P,E=read(name);R={}
 for f in frames:
  q=outline(P,E,f);a=sources[f]
  # Retain branch order by y; separate anterior jaw from neck, and posterior
  # from anterior. Transition can be near horizontal; compare segments with
  # their Euclidean spatial distance and actual oriented tangent.
  reg={}
  if f in (0,140):
   for side,k in [('imageLeft',0),('imageRight',1)]:
    reg[side+'Jaw']=region(a,q,245,281,k);reg[side+'Neck']=region(a,q,292,323,k)
  else:
   front=0 if f<140 else 1;back=1-front
   for key,lo,hi,k in [('anteriorMandible',245,278,front),('chinToThroat',274,297,front),('anteriorNeck',292,323,front),('posteriorOcciputNeck',245,309,back)]:reg[key]=region(a,q,lo,hi,k)
   reg['sourceAndModelLargestChinThroatTurn']={'source':turn(a,front),'actual':turn(q,front)}
  R[f]=reg
 out[name]={'actualGlbSha256':sha,'actualPhysicalParts':11,'views':R}
r={'scope':'Independent actual stored ordinary GLB physical geometry, region-separated moving source and model contour polylines, symmetric segment midpoint distance and tangent acceptance (<=35 degrees and <=6px). Tangent compatibility is diagnostic after one fit, not fit objective; same historical source and fixed approximate camera, no 3D ground truth. Abrupt apparent extrema changes treated as 2D connecting support intervals, not fixed 3D points.','results':out}
(D/'continuous-jaw-region-check.json').write_text(json.dumps(r,indent=2)+'\n')
for f in frames:
 print('frame',f)
 for k in out[names[0]]['views'][f]:
  z=[out[n]['views'][f][k]for n in names]
  if k=='sourceAndModelLargestChinThroatTurn':print(k,[q['actual'] for q in z],'source',z[0]['source'])
  else:print(k,'distance',[round(v['meanDistancePx'],3)for v in z],'angle',[round(v['nearestTangentP95Deg'],2)for v in z],'compatible',[v['within35DegAnd6Px']for v in z])
print('receipt',hashlib.sha256((D/'continuous-jaw-region-check.json').read_bytes()).hexdigest())
