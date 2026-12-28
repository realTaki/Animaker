"""Independent direct binary readback and actual fixed camera contour check.
Same observed source frames; neither occluded posterior nor rear 3D truth
scored. H-normalized design units. No camera-dependent geometry."""
from pathlib import Path
import sys,json,collections,hashlib,struct
import numpy as np
from PIL import Image
from scipy.ndimage import label
D=Path(__file__).resolve().parent;par=D.parent
sys.path.insert(0,str(par.parents[1]/'base/qa'))
from strict_crossing_gate import mesh,exact,cross_exact
glb=D/'native-face.glb';raw=glb.read_bytes();jl,_=struct.unpack_from('<II',raw,12);g=json.loads(raw[20:20+jl]);buf=raw[28+jl:]
def acc(i):
 a=g['accessors'][i];v=g['bufferViews'][a['bufferView']];dt=np.dtype({5126:'<f4',5123:'<u2',5125:'<u4'}[a['componentType']]);n={'VEC2':2,'VEC3':3,'SCALAR':1}[a['type']];off=v.get('byteOffset',0)+a.get('byteOffset',0);return np.ndarray((a['count'],n),dtype=dt,buffer=buf,offset=off,strides=(v.get('byteStride',n*dt.itemsize),dt.itemsize)).copy()
groups=[];ns=[];off=0;ff=[];pp=[]
for node in ['native_main_skin_and_common_collar','native_inner_eye_skin','native_R_shallow_optic','native_L_shallow_optic']:
 sha,p,f,_=mesh(glb,node,0);groups.append((p,f));n=next(x for x in g['nodes']if x['name']==node);pr=g['meshes'][n['mesh']]['primitives'][0];ns.append(acc(pr['attributes']['NORMAL']))
 pp.append(p);ff.append(f+off);off+=len(p)
P=np.vstack(pp);F=np.vstack(ff);Q,ix=np.unique(P,axis=0,return_inverse=True);I=ix[F]
def edges(f):
 e=collections.defaultdict(list)
 for k,t in enumerate(f):
  for a,b in zip(t,np.roll(t,-1)):e[tuple(sorted((int(a),int(b))))].append((k,int(a),int(b)))
 return e
E=edges(I);bd=[k for k,l in E.items()if len(l)==1];bad=[k for k,l in E.items()if len(l)>2 or len(l)==2 and l[0][1:]!=l[1][1:][::-1]]
t=Q[I];nn=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]);area=np.linalg.norm(nn,axis=1);nn/=area[:,None]
crosses=exact(Q,I,np.ones(len(I),bool));ranges=np.cumsum([0]+[len(f)for p,f in groups]);rim=collections.defaultdict(list)
for e,l in E.items():
 if len(l)!=2:continue
 a,b=[v[0]for v in l];j,k=np.searchsorted(ranges[1:],(a,b),side='right')
 if j!=k:rim[tuple(sorted((int(j),int(k))))].append(float(np.degrees(np.arccos(np.clip(nn[a]@nn[b],-1,1)))))
# All same material seams actual P/N exact. Outer normal attribute from same
# original parent coordinate field, independent of per-vertex shading elsewhere.
maps=[{tuple(v):n for v,n in zip(p,n0)}for (p,f),n0 in zip(groups,ns)]
normalMatch={}
for j,k in [(0,1),(1,2),(1,3)]:
 common=set(maps[j])&set(maps[k]);normalMatch[f'{j}:{k}']={'vertices':len(common),'sameNormals':sum(np.array_equal(maps[j][q],maps[k][q])for q in common)}
base=np.load(D/'front.npz');bP=base['P'];bF=base['F'];reg=base['region'];t0=bP[bF];n0=np.cross(t0[:,1]-t0[:,0],t0[:,2]-t0[:,0]);N=np.zeros_like(bP)
for j in range(3):np.add.at(N,bF[:,j],n0)
N=(N/np.linalg.norm(N,axis=1)[:,None]).astype('float32')
baseMap={tuple(p):n for p,n in zip(bP,N)}
assert all(np.array_equal(n,baseMap[p])for p,n in maps[0].items())
actualTriangles=set(tuple(map(tuple,t))for t in Q[I[:ranges[1]]]);fixed=sum(tuple(map(tuple,t))in actualTriangles for t in bP[bF[reg!='eye.core']])
def contour(P,F,o,Y):
 e=np.unique(np.sort(np.vstack([F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]]),axis=1),axis=0);ang=np.deg2rad(o['yaw']);u=o['centerX']+264*(P[:,0]*np.cos(ang)-P[:,2]*np.sin(ang));v=180-(P[:,1]-o['centerY'])*264;u=u[e];v=v[e];dy=v[:,1]-v[:,0];out=[]
 for y in Y:
  m=(v.min(1)<=y)&(v.max(1)>=y)&(abs(dy)>1e-12);x=u[m,0]+(y-v[m,0])/dy[m]*(u[m,1]-u[m,0]);out.append([x.min(),x.max()]if len(x)else[float('nan')]*2)
 return np.array(out)
old=np.load(par/'macro-fit.npz')['high'];oldF=np.asarray(json.loads((par/'cage-inspect.json').read_text())['headF']);m5=np.load(par/'m5-carrier.npz')
cams=json.loads((par/'registered-cameras.json').read_text())['frames']
errors={}
def nearest2(a,b):
 d=np.diff(b,axis=0);v=a[:,None]-b[:-1];t=np.clip((v*d).sum(2)/(d*d).sum(1),0,1);return np.sqrt(((v-t[:,:,None]*d)**2).sum(2)).min(1)
for f,j in [('86',0),('176',1)]:
 o=cams[f];mask=np.asarray(Image.open(par/'source'/f'whole-f{int(f):03d}.png'))>128
 # true anterior profile only; avoid missing rear/ear/neck and lower crop.
 for name,hs in [('main',(.045,.90)),('noseLipChin',(.045,.30))]:
  Y=np.arange(round(o['crownTopRow']+(1-hs[1])*264),round(o['crownTopRow']+(1-hs[0])*264),2)
  s=np.array([np.flatnonzero(mask[y]).min()if j==0 else np.flatnonzero(mask[y]).max()+1 for y in Y]);rr={}
  for nm,p,ff in [('M1',old,oldF),('M5',m5['P'],m5['F']),('native',Q,I)]:
   c=contour(p,ff,o,Y)[:,j];ok=np.isfinite(c);assert ok.all()
   a=np.c_[s,Y];b=np.c_[c,Y];er=np.r_[nearest2(a,b),nearest2(b,a)]
   rr[nm]={'meanPx':float(er.mean()),'p95Px':float(np.percentile(er,95))}
  errors[f+':'+name]=rr
# Actual visible strong red iris-color components, not entire aperture,
# threshold held identical both observed source and actual ordinary PBR.
def red(a):
 r,g,b=a.astype(int).transpose(2,0,1);iy,ix=np.indices(r.shape);m=(r-g>50)&(b-g>10)&(r>100)&(iy>180)&(iy<250);l,n=label(m);sizes=np.bincount(l.ravel());inds=(np.argsort(sizes[1:])[::-1]+1);o=[]
 for i in inds[:2]:
  if sizes[i]<15:continue
  y,x=np.where(l==i);o.append([int(len(x)),int(x.max()-x.min()+1),int(y.max()-y.min()+1)])
 return o
im=Image.open(D/'native-face-actual.png').convert('RGB');opt={};w=310
for j,f in enumerate([0,42,86,176,76,210]):
 src=np.asarray(Image.open(par/'source'/f'crop-f{f:03d}.png').convert('RGB'));act=np.asarray(im.crop((j*w,0,(j+1)*w,360)));opt[str(f)]={'source':red(src),'actual':red(act)}
r={'scope':'Actual standard GLB exact Float32 P/I readback, Float64 strict geometry; only original front shell. Actual fixed observed two source anterior profiles, not full head/silhouette accuracy or held truth. Iris RGB threshold diagnostic only, dependent on material.','sha256':sha,'actualPrimitives':[{'V':len(p),'T':len(f)}for p,f in groups],'weldedV':len(Q),'triangles':len(I),'euler':len(Q)-len(E)+len(I),'boundaryEdges':len(bd),'wrongWindingOrNonmanifold':len(bad),'degenerate':int((area<=1e-12).sum()),'strictSelf':len(crosses),'strictOuterInner':len(cross_exact(*groups[0],*groups[1])),'actualOuterProtectedTriangleTuplesExact':fixed,'actualOuterPositionsAndNormalBytesExact':len(maps[0]),'actualSeamNormalsExact':normalMatch,'physicalSeamAngles':{str(k):{'edges':len(v),'p95Deg':float(np.percentile(v,95)),'maxDeg':max(v)}for k,v in rim.items()},'actualAnteriorProfileErrors':errors,'actualStrongRedIrisComponentsAreaWidthHeightPx':opt}
print(json.dumps(r,indent=2));(D/'actual-readback.json').write_text(json.dumps(r,indent=2)+'\n')
assert len(Q)==817 and len(I)==1576 and len(bd)==56 and not len(bad)and not len(crosses)and fixed==1016
