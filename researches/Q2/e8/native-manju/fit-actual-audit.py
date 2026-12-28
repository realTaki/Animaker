"""Direct actual binary readback for all three matched original face arms.
No re-fit. Actual mesh edge topology, cross-primitive rest crossings, genuine
fitted physical control mesh deformation and source profile/iris diagnostics."""
from pathlib import Path
import sys,json,collections,struct,hashlib
import numpy as np
from scipy.ndimage import label
from PIL import Image
D=Path(__file__).resolve().parent;par=D.parent;sys.path.insert(0,str(par.parents[1]/'base/qa'))
from strict_crossing_gate import mesh,exact,cross_exact
def edge(f):
 e=collections.defaultdict(list)
 for k,t in enumerate(f):
  for a,b in zip(t,np.roll(t,-1)):e[tuple(sorted((int(a),int(b))))].append((k,int(a),int(b)))
 return e
def norm(p,f):
 t=p[f];n=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]);a=np.linalg.norm(n,axis=1);return n/np.maximum(a[:,None],1e-20),a
def report_angles(a):return {'edges':len(a),'p95Deg':float(np.percentile(a,95)),'maxDeg':float(max(a)),'over40':int(np.sum(np.asarray(a)>40))}
base=np.load(D/'front.npz');bf,bp=base['F'],base['P'];be=edge(bf);bn,_=norm(bp,bf);sameEyeEdges=[];sameLowerEdges=[]
for e,l in be.items():
 if len(l)!=2:continue
 x,y,z=bp[list(e)].mean(0)
 if .075<abs(x)<.33 and .265<y<.44:sameEyeEdges.append(e)
 if .08<abs(x)<.28 and .08<y<.45:sameLowerEdges.append(e)
def angles(p,f,ee,edges):
 n,_=norm(p,f);return np.array([np.degrees(np.arccos(np.clip(n[ee[e][0][0]]@n[ee[e][1][0]],-1,1)))for e in edges])
a0=angles(bp,bf,be,sameEyeEdges);a1=angles(bp,bf,be,sameLowerEdges)
def contour(p,f,o,Y):
 ed=np.unique(np.sort(np.vstack([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]]),axis=1),axis=0);a=np.deg2rad(o['yaw']);u=o['centerX']+264*(p[:,0]*np.cos(a)-p[:,2]*np.sin(a));v=180-(p[:,1]-o['centerY'])*264;u=u[ed];v=v[ed];dy=v[:,1]-v[:,0];out=[]
 for y in Y:
  m=(v.min(1)<=y)&(v.max(1)>=y)&(abs(dy)>1e-12);x=u[m,0]+(y-v[m,0])/dy[m]*(u[m,1]-u[m,0]);out.append([x.min(),x.max()]if len(x)else[float('nan')]*2)
 return np.array(out)
def nearest2(a,b):
 d=np.diff(b,axis=0);v=a[:,None]-b[:-1];t=np.clip((v*d).sum(2)/(d*d).sum(1),0,1);return np.sqrt(((v-t[:,:,None]*d)**2).sum(2)).min(1)
cams=json.loads((par/'registered-cameras.json').read_text())['frames'];cams['40']=json.loads((D/'hrnet-f040-camera.json').read_text())
im=Image.open(D/'actual-fit-3arms.png').convert('RGB')
def red(a):
 r,g,b=a.astype(int).transpose(2,0,1);iy,ix=np.indices(r.shape);m=(r-g>50)&(b-g>10)&(r>100)&(iy>180)&(iy<250);l,n=label(m);z=np.bincount(l.ravel());o=[]
 for i in (np.argsort(z[1:])[::-1]+1)[:2]:
  if z[i]<15:continue
  y,x=np.where(l==i);o.append([int(len(x)),int(x.max()-x.min()+1),int(y.max()-y.min()+1)])
 return o
results={}
for ar,pre in enumerate(['base','manual','hrnet']):
 fn=D/('native-face.glb'if pre=='base'else f'fit-{pre}-native-face.glb');raw=fn.read_bytes();jl,_=struct.unpack_from('<II',raw,12);g=json.loads(raw[20:20+jl]);buf=raw[28+jl:]
 def acc(i):
  a=g['accessors'][i];v=g['bufferViews'][a['bufferView']];dt=np.dtype({5126:'<f4',5123:'<u2',5125:'<u4'}[a['componentType']]);n={'SCALAR':1,'VEC2':2,'VEC3':3}[a['type']];return np.ndarray((a['count'],n),dt,buffer=buf,offset=v.get('byteOffset',0)+a.get('byteOffset',0),strides=(v.get('byteStride',dt.itemsize*n),dt.itemsize)).copy()
 groups=[];pp=[];ff=[];ns=[];off=0
 for node in ['native_main_skin_and_common_collar','native_inner_eye_skin','native_R_shallow_optic','native_L_shallow_optic']:
  sha,p,f,_=mesh(fn,node,0);groups.append((p,f));pp.append(p);ff.append(f+off);off+=len(p);x=next(x for x in g['nodes']if x['name']==node);ns.append(acc(g['meshes'][x['mesh']]['primitives'][0]['attributes']['NORMAL']))
 P=np.vstack(pp);F=np.vstack(ff);Q,iv=np.unique(P,axis=0,return_inverse=True);I=iv[F];E=edge(I);nn,ar2=norm(Q,I);boundary=[e for e,l in E.items()if len(l)==1];bad=[e for e,l in E.items()if len(l)>2 or len(l)==2 and l[0][1:]!=l[1][1:][::-1]]
 strict=len(exact(Q,I,np.ones(len(I),bool)));pairs={f'{j}:{k}':len(cross_exact(*groups[j],*groups[k]))for j in range(4)for k in range(j+1,4)}
 xr=np.cumsum([0]+[len(f)for p,f in groups]);turn=collections.defaultdict(list)
 for e,l in E.items():
  if len(l)!=2:continue
  i,j=[q[0]for q in l];a,b=np.searchsorted(xr[1:],(i,j),side='right')
  if a!=b:turn[f'{min(a,b)}:{max(a,b)}'].append(float(np.degrees(np.arccos(np.clip(nn[i]@nn[j],-1,1)))))
 maps=[{tuple(p):n for p,n in zip(g[0],n0)}for g,n0 in zip(groups,ns)];seams={}
 for j,k in [(0,1),(1,2),(1,3)]:
  cv=set(maps[j])&set(maps[k]);seams[f'{j}:{k}']={'vertices':len(cv),'normalExact':sum(np.array_equal(maps[j][p],maps[k][p])for p in cv)}
 pc=bp if pre=='base' else np.load(D/f'fit-{pre}.npz')['P'];cN=np.zeros_like(pc);tt=pc[bf];nv=np.cross(tt[:,1]-tt[:,0],tt[:,2]-tt[:,0])
 for j in range(3):np.add.at(cN,bf[:,j],nv)
 cN=(cN/np.linalg.norm(cN,axis=1)[:,None]).astype('float32');mp={tuple(p):n for p,n in zip(pc,cN)}
 outerExact=sum(np.array_equal(mp[p],n)for p,n in maps[0].items())
 ot=set(tuple(map(tuple,t))for t in Q[I[:xr[1]]]);outerT=sum(tuple(map(tuple,t))in ot for t in pc[bf[base['region']!='eye.core']])
 aa=angles(pc,bf,be,sameEyeEdges);ab=angles(pc,bf,be,sameLowerEdges)
 profiles={}
 for f,j in [('86',0),('176',1)]:
  o=cams[f];m=np.asarray(Image.open(par/'source'/f'whole-f{int(f):03d}.png'))>128
  Y=np.arange(round(o['crownTopRow']+.1*264),round(o['crownTopRow']+.955*264),2)
  x=np.array([np.flatnonzero(m[y]).min()if j==0 else np.flatnonzero(m[y]).max()+1 for y in Y]);c=contour(Q,I,o,Y)[:,j];assert np.isfinite(c).all()
  u=np.c_[x,Y];v=np.c_[c,Y];e=np.r_[nearest2(u,v),nearest2(v,u)];profiles[f]={'meanPx':float(e.mean()),'p95Px':float(np.percentile(e,95))}
 iris={}
 for j,f in enumerate([0,40,42,86,176,210]):
  src=np.asarray(Image.open(D/'source-f040.png'if f==40 else par/'source'/f'crop-f{f:03d}.png').convert('RGB'));act=np.asarray(im.crop((j*310,ar*360,(j+1)*310,(ar+1)*360)));iris[str(f)]={'source':red(src),'actual':red(act)}
 results[pre]={'sha256':sha,'weldedV':len(Q),'triangles':len(I),'boundaryEdges':len(boundary),'Euler':len(Q)-len(E)+len(I),'badEdges':len(bad),'degenerate':int((ar2<=1e-12).sum()),'frontProjectedFlip':int((nn[:,2]<=0).sum()),'strictGlobal':strict,'strictEveryPrimitivePair':pairs,'exactOuterTrianglesRelativeToOwnParent':outerT,'exactOuterPNRelativeToOwnParent':outerExact,'physicalSeamTurn':{k:report_angles(v)for k,v in turn.items()},'seamNormals':seams,'sameCarrierEyeEdgeAngles':report_angles(aa),'sameCarrierLowerCheekAngles':report_angles(ab),'carrierEyeEdgesIncreaseOver10Deg':int((aa>a0+10).sum()),'carrierLowerEdgesIncreaseOver10Deg':int((ab>a1+10).sum()),'actualAnteriorProfile':profiles,'actualStrongRedIrisComponents':iris}
 assert not (bad or strict or sum(pairs.values())or (ar2<=1e-12).any()or(nn[:,2]<=0).any())and len(boundary)==56 and outerT==1016 and outerExact==563
out={'scope':'Three actual ordinary fixed front-only GLBs, direct Float32 decode and Float64 strict geometry, no rig/morph. Same original indexed carrier angle region compares identical IDs, post aperture actual seam geometry separately. Iris color metric is actual threshold, not aperture or truth. Historical source contour anterior only.','results':results}
(D/'fit-actual-audit.json').write_text(json.dumps(out,indent=2)+'\n')
for k,v in results.items():print(k,{x:v[x]for x in ('weldedV','triangles','strictGlobal','strictEveryPrimitivePair','sameCarrierEyeEdgeAngles','sameCarrierLowerCheekAngles','carrierEyeEdgesIncreaseOver10Deg','actualAnteriorProfile')},'f86 iris',v['actualStrongRedIrisComponents']['86'])
