"""Frozen Q2/e4 original synthetic shape exercise; no reference assets."""
from pathlib import Path
import sys,json,hashlib,struct,time
from collections import Counter
import numpy as np
from PIL import Image,ImageDraw,ImageFont
D=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
spec=json.loads((D/'preregister.json').read_text());assert sha(D/'preregister.json')=='4907ff8ed07b41137629783506d0fde4cf1d3aa61e83bdfa239d3721c959e299'
N=25;S=256;px=3.;pairs=np.array(spec['mesh']['modePairs'])
x,y=np.meshgrid(np.linspace(-25,25,N),np.linspace(-20,20,N));XY=np.c_[x.ravel(),y.ravel()]
B=np.sin((XY[:,0,None]+25)/50*np.pi*pairs[:,0])*np.sin((XY[:,1,None]+20)/40*np.pi*pairs[:,1])
rim=(abs(XY[:,0])==25)|(abs(XY[:,1])==20);B[rim]=0.
F=[]
for j in range(N-1):
 for i in range(N-1):
  a=j*N+i;b=a+1;c=b+N;d=a+N;F.extend([[a,b,c],[a,c,d]])
F=np.array(F,np.int32)
FIT=[tuple(q) for q in spec['fitAngles']];ORD=[tuple(q)for q in spec['heldOrdinaryAngles']];GRA=[tuple(q)for q in spec['heldGrazingAngles']]
assert len(set(FIT+ORD+GRA))==17
MARK=np.array([j*N+i for j in [6,12,18] for i in [6,12,18]])
def physical(beta): return (np.c_[XY,B@np.asarray(beta)]*.001).astype('<f4').astype(float)*1000
def write_glb(name,p):
 f=F.astype('<u4');pp=(p*.001).astype('<f4');n=np.cross(pp[f[:,1]]-pp[f[:,0]],pp[f[:,2]]-pp[f[:,0]]);ns=np.zeros_like(pp)
 for i in range(3):np.add.at(ns,f[:,i],n)
 ns/=np.linalg.norm(ns,axis=1)[:,None]
 arrays=[pp,ns.astype('<f4'),f.ravel()];buf=b'';views=[];acs=[]
 for i,a in enumerate(arrays):
  views.append({'buffer':0,'byteOffset':len(buf),'byteLength':a.nbytes});buf+=a.tobytes()
  acs.append({'bufferView':i,'componentType':5125 if i==2 else 5126,'count':len(a),'type':'SCALAR'if i==2 else 'VEC3'})
 acs[0].update(min=pp.min(0).tolist(),max=pp.max(0).tolist())
 j=dict(asset=dict(version='2.0',generator='Original synthetic zero-boundary relief chart'),scene=0,scenes=[dict(nodes=[0])],nodes=[dict(mesh=0,name='Original independent chart')],meshes=[dict(primitives=[dict(attributes=dict(POSITION=0,NORMAL=1),indices=2,material=0)])],materials=[dict(pbrMetallicRoughness=dict(baseColorFactor=[.65,.7,.76,1.],metallicFactor=0,roughnessFactor=1.))],accessors=acs,bufferViews=views,buffers=[dict(byteLength=len(buf))])
 a=json.dumps(j,separators=(',',':')).encode();a+=b' '*(-len(a)%4);data=struct.pack('<4sII',b'glTF',2,28+len(a)+len(buf))+struct.pack('<I4s',len(a),b'JSON')+a+struct.pack('<I4s',len(buf),b'BIN\0')+buf
 path=D/(name+'.glb');path.write_bytes(data);v,t=read_glb(path);assert np.array_equal(v,p) and np.array_equal(t,F);return sha(path)
def read_glb(path):
 raw=Path(path).read_bytes();n=struct.unpack_from('<I',raw,12)[0];g=json.loads(raw[20:20+n]);bb=raw[28+n:]
 def acc(i,dt,nc):
  a=g['accessors'][i];v=g['bufferViews'][a['bufferView']]
  return np.frombuffer(bb,dt,count=a['count']*nc,offset=v['byteOffset']).reshape(-1,nc)
 return acc(0,'<f4',3).astype(float)*1000,acc(2,'<u4',1).reshape(-1,3).astype(int)
def camera(angle):
 a,b=np.deg2rad(angle);sa,ca=np.sin(a),np.cos(a);sb,cb=np.sin(b),np.cos(b)
 return np.array([[ca,0.,-sa],[sa*sb,-cb,ca*sb]]),np.array([sa*cb,sb,ca*cb])
def project(p,angle):
 A,d=camera(angle);return (p@A.T)*px+S/2,p@d
def normals(p):
 q=p[F];return np.cross(q[:,1]-q[:,0],q[:,2]-q[:,0])
def raster(p,angle):
 q,z=project(p,angle);d=camera(angle)[1];nf=normals(p);fi=np.flatnonzero(nf@d>1e-10)
 dep=np.full((S,S),-np.inf);ids=np.full((S,S),-1,np.int32)
 for k in fi:
  ff=F[k];u=q[ff];w=z[ff];a,b,c=u;det=np.linalg.det(np.stack([b-a,c-a]))
  if abs(det)<1e-14:continue
  x0=max(0,int(np.floor(u[:,0].min()-.5)));x1=min(S-1,int(np.ceil(u[:,0].max()-.5)))
  y0=max(0,int(np.floor(u[:,1].min()-.5)));y1=min(S-1,int(np.ceil(u[:,1].max()-.5)))
  if x0>x1 or y0>y1:continue
  X=np.arange(x0,x1+1)[None,:]+.5-a[0];Y=np.arange(y0,y1+1)[:,None]+.5-a[1]
  r=(X*(c-a)[1]-Y*(c-a)[0])/det;s=((b-a)[0]*Y-(b-a)[1]*X)/det
  rt=w[0]+r*(w[1]-w[0])+s*(w[2]-w[0]);rr=dep[y0:y1+1,x0:x1+1];ii=ids[y0:y1+1,x0:x1+1]
  take=(r>=-1e-10)&(s>=-1e-10)&(r+s<=1+1e-10)&(rt>rr);rr[take]=rt[take];ii[take]=k
 dep[ids<0]=np.nan
 return dep,ids,int(len(fi))
def slope(beta,p):
 # Analytic component bounds (also apply to exact unrounded piecewise
 # lattice via horizontal and vertical edges). Independent actual gradient
 # on final decoded Float32 triangles is -normal_xy / normal_z.
 g=np.array([np.sum(abs(beta)*pairs[:,0])*np.pi/50,np.sum(abs(beta)*pairs[:,1])*np.pi/40])
 n=normals(p);assert (n[:,2]>0).all()
 return float(np.linalg.norm(g)),float(np.linalg.norm(n[:,:2]/n[:,2,None],axis=1).max())
def gain(angle):
 a,_=camera(angle);return float(np.linalg.norm(np.linalg.solve(a[:,:2],a[:,2])))
def topology(p):
 from collections import defaultdict
 E=defaultdict(list)
 for t in F:
  for a,b in zip(t,np.roll(t,-1)):E[tuple(sorted((a,b)))].append((a,b))
 bd=[k for k,v in E.items()if len(v)==1];de=Counter(v for e in bd for v in e);n=normals(p)
 import os
 qa=Path(os.environ['ANIMAKER_QA_DIR']).resolve()
 if sha(qa/'strict_crossing_gate.py')!='21ffac1bfb38eb94ba8c066911c193da1b5b05a8484c00a01f5659f9583031e8':
  raise RuntimeError('Canonical strict crossing gate differs from frozen reproduction dependency')
 sys.path.insert(0,str(qa))
 from strict_crossing_gate import exact
 strict=len(exact(p/1000,F,np.ones(len(F),bool)))
 return dict(V=len(p),T=len(F),Euler=len(p)-len(E)+len(F),boundaryEdges=len(bd),boundaryNonDegree2=sum(x!=2 for x in de.values()),nonManifoldEdges=sum(len(v)>2 for v in E.values()),sameWinding=sum(len(v)==2 and v[0]==v[1]for v in E.values()),orphans=len(p)-len(np.unique(F)),minAreaMm2=float(np.linalg.norm(n,axis=1).min()/2),positiveXYTriangles=int((n[:,2]>0).sum()),strictSelf=int(strict))
def marker_solution(observations,flat):
 # Only known XY flat chart, fixed known mode chart and 2D matched markers;
 # never observes source beta, depth raster, true XYZ or held data.
 C=[];b=[]
 for angle,Q in observations:
  A,_=camera(angle);p0=project(flat[MARK],angle)[0]
  C.append((px*A[:,2][None,:,None]*B[MARK,None,:]).reshape(-1,len(pairs)));b.append((Q-p0).ravel())
 M=np.vstack(C);v=np.concatenate(b);a=np.linalg.lstsq(M,v,rcond=None)[0];s=np.linalg.svd(M,compute_uv=False)
 return a,dict(rank=int(np.linalg.matrix_rank(M)),singularValues=s.tolist(),condition=float(s[0]/s[-1]),residualRMSPx=float(np.sqrt(np.mean((M@a-v)**2))),observations=int(len(v)),markerIdentityCount=int(len(MARK)))
def compare(g,p):
 m=np.isfinite(g);c=np.isfinite(p);u=m|c;i=m&c;e=p[i]-g[i]
 return dict(sourcePixels=int(m.sum()),candidatePixels=int(c.sum()),xorPixels=int((m^c).sum()),missing=int((m&~c).sum()),extra=int((c&~m).sum()),IoU=float(i.sum()/u.sum())if u.any()else None,depthMAEMm=float(np.mean(abs(e)))if len(e)else None,depthRMSEMm=float(np.sqrt(np.mean(e**2)))if len(e)else None)
def phys(name,beta):
 p=physical(beta);h=write_glb(name,p)
 return p,dict(sha256=h,topology=topology(p),analyticLipschitz=slope(np.asarray(beta),p)[0],actualPLLipschitz=slope(np.asarray(beta),p)[1])
def guard(g):
 return g['T']==len(F) and g['V']==len(XY) and g['Euler']==1 and g['boundaryEdges']==96 and g['positiveXYTriangles']==len(F) and g['minAreaMm2']>0 and not any(g[k]for k in ['boundaryNonDegree2','nonManifoldEdges','sameWinding','orphans','strictSelf'])
def anglekey(q):return ','.join(str(v)for v in q)
t0=time.perf_counter();flat,fg=phys('flat',np.zeros(6));assert guard(fg['topology'])
fr={q:raster(flat,q)[0]for q in FIT}
frozen=dict(scope='Train-only actual candidates; independent synthetic truth specified in protocol; no held renders created before this file.',preregisterSHA=sha(D/'preregister.json'),scriptSHA=sha(__file__),flat=fg,trials={})
for tr in spec['knownTrials']:
 name=tr['name'];coef=np.array(tr['betaMm']);p,pg=phys(name+'-truth',coef);o,og=phys(name+'-opposite',-coef);assert guard(pg['topology']) and guard(og['topology'])
 rr={};visible=set()
 for q in FIT:
  g,ids,face=raster(p,q);c,_,f2=raster(o,q);visible.update(np.unique(ids[ids>=0]).tolist())
  rr[anglekey(q)]={'sourceFacingTriangles':face,'actualVisibleTriangleIDs':int(len(np.unique(ids[ids>=0]))),'flat':compare(g,fr[q]),'opposite':compare(g,c),'analyticInjectivityProduct':max(pg['analyticLipschitz'],og['analyticLipschitz'])*gain(q),'actualPLInjectivityProduct':max(pg['actualPLLipschitz'],og['actualPLLipschitz'])*gain(q)}
 # The proven fixed-boundary injectivity and positive source triangle
 # facing are necessary to certify exact continuous marker visibility.
 assert all(v['actualPLInjectivityProduct']<1 and v['sourceFacingTriangles']==len(F) for v in rr.values())
 exact2d=[(q,project(p[MARK],q)[0])for q in FIT];rng=np.random.default_rng(tr['noiseSeed']);noisy=[(q,x+rng.normal(0,.25,x.shape))for q,x in exact2d]
 rec={'truth':pg,'opposite':og,'train':rr,'trainVisibleTriangleUnion':len(visible),'oppositeCorrespondingHeightRMSMm':float(np.sqrt(np.mean((p[:,2]-o[:,2])**2))),'markers':{}}
 for k,obs in [('exact',exact2d),('noise025',noisy)]:
  a,fitrec=marker_solution(obs,flat);m,mg=phys(name+'-markers-'+k,a);assert guard(mg['topology'])
  rec['markers'][k]={'fit':fitrec,'actualGeometry':mg,'fitBetaMm':a.tolist(),'heightRMSMm':float(np.sqrt(np.mean((m[:,2]-p[:,2])**2)))}
 frozen['trials'][name]=rec;print(name,'train XORs',sum(v['flat']['xorPixels']+v['opposite']['xorPixels']for v in rr.values()),'actual all visible',len(visible),'opposite RMS',rec['oppositeCorrespondingHeightRMSMm'],'markers',[(k,v['heightRMSMm'])for k,v in rec['markers'].items()],flush=True)
# Finite-difference actual triangle-mask Jacobian. No depth or GT markers
# passed to this operation. Test each signed perturbation before any held.
a=np.array(spec['knownTrials'][0]['betaMm']);J=[];fd=[]
for i in range(6):
 h=np.eye(6)[i]*.05;plus=physical(a+h);minus=physical(a-h);col=[];xr=[]
 for q in FIT:
  g=np.isfinite(raster(plus,q)[0]);p=np.isfinite(raster(minus,q)[0]);col.append((g.astype(np.int8)-p.astype(np.int8)).ravel());xr.append(int(np.sum(g^p)))
 c=np.concatenate(col).astype(float)/.1;J.append(c);fd.append({'mode':pairs[i].tolist(),'perViewXOR':xr,'columnNorm':float(np.linalg.norm(c))})
J=np.stack(J,axis=1);# for deterministic rank, Gram matrix is 6x6
s=np.sqrt(np.maximum(0,np.linalg.eigvalsh(J.T@J)))[::-1]
frozen['actualFiniteDifferenceMaskJacobian']={'perturbationMm':.05,'columns':fd,'singularValues':s.tolist(),'rank':int(np.sum(s>1e-9))}
frozen['fitSeconds']=time.perf_counter()-t0
fp=D/'joint-frozen-candidates.json';fp.write_text(json.dumps(frozen,indent=2,allow_nan=False));freeze=sha(fp);print('JOINT FREEZE',freeze,'rank',frozen['actualFiniteDifferenceMaskJacobian']['rank'],'train sec',round(frozen['fitSeconds'],1),flush=True)
# All held projections and true-depth comparisons begin strictly after freeze.
out={'scope':'Logical held camera isolation; exact same original synthetic geometry, fixed known cameras; true held masks/depth generated only after actual GLB fit freeze; no further fitting.', 'freezeSHA':freeze,'preregisterSHA':sha(D/'preregister.json'),'trials':{}}
assert sha(fp)==freeze
for tr in spec['knownTrials']:
 name=tr['name'];r=frozen['trials'][name];p,t=read_glb(D/(name+'-truth.glb'));o,t=read_glb(D/(name+'-opposite.glb'));f,t=read_glb(D/'flat.glb');modes={'flat':f,'opposite':o}
 for k in r['markers']:
  q,t=read_glb(D/(name+'-markers-'+k+'.glb'));modes['marker-'+k]=q
 rr={}
 for a in ORD+GRA:
  g,ids,face=raster(p,a);row=dict(angle=a,group='ordinary'if a in ORD else 'grazing',sourceFacingTriangles=face,actualVisibleTriangleIDs=int(len(np.unique(ids[ids>=0]))),analyticInjectivityProduct=max(r['truth']['analyticLipschitz'],r['opposite']['analyticLipschitz'])*gain(a),actualPLInjectivityProduct=max(r['truth']['actualPLLipschitz'],r['opposite']['actualPLLipschitz'])*gain(a),models={})
  for k,m in modes.items():
   z,ii,ff=raster(m,a);row['models'][k]={**compare(g,z),'candidateFacingTriangles':ff,'candidateVisibleTriangleIDs':int(len(np.unique(ii[ii>=0])))}
  rr[anglekey(a)]=row
 out['trials'][name]={'held':rr}
 for subset,angles in [('ordinary',ORD),('grazing',GRA)]:
  q=[rr[anglekey(a)]for a in angles];out['trials'][name][subset]={m:{'xorTotal':sum(v['models'][m]['xorPixels']for v in q),'depthMAEMmMacro':float(np.mean([v['models'][m]['depthMAEMm']for v in q if v['models'][m]['depthMAEMm']is not None]))}for m in modes}
 print(name,'held',out['trials'][name]['ordinary'],out['trials'][name]['grazing'],flush=True)
a=frozen['trials']['relief-A'];checks={
 'allOrdinaryInjectivity':all(v['analyticInjectivityProduct']<1 and v['actualPLInjectivityProduct']<1 for r in frozen['trials'].values()for v in r['train'].values())and all(v['analyticInjectivityProduct']<1 and v['actualPLInjectivityProduct']<1 for r in out['trials'].values()for v in r['held'].values()if v['group']=='ordinary'),
 'allOrdinaryActualMaskXORZero':all(v[k]['xorPixels']==0 for r in frozen['trials'].values()for v in r['train'].values()for k in ['flat','opposite'])and all(r['ordinary'][k]['xorTotal']==0 for r in out['trials'].values()for k in ['flat','opposite']),
 'distinctOppositeHeightAndFrontDepth':a['oppositeCorrespondingHeightRMSMm']>1 and a['train']['0,0']['opposite']['depthMAEMm']>1,
 'allActualTrianglesFrontVisible':all(r['train']['0,0']['actualVisibleTriangleIDs']==len(F)and r['trainVisibleTriangleUnion']==len(F)for r in frozen['trials'].values()),
 'actualMaskFDRankZero':frozen['actualFiniteDifferenceMaskJacobian']['rank']==0,
 'markerRankAccuracy':all(v['fit']['rank']==6 and v['fit']['condition']<100 and v['heightRMSMm']<(.001 if k=='exact'else .25)for r in frozen['trials'].values()for k,v in r['markers'].items()),
 'physical':guard(fg['topology'])and all(guard(r[k]['topology'])for r in frozen['trials'].values()for k in ['truth','opposite'])and all(guard(v['actualGeometry']['topology'])for r in frozen['trials'].values()for v in r['markers'].values())}
out['gates']=checks;out['primaryPass']=all(checks.values());out['grazingSecondaryOppositeMaskNonzero']=any(r['grazing']['opposite']['xorTotal']>0 for r in out['trials'].values())
out['totalSeconds']=time.perf_counter()-t0
p=D/'actual-held-results.json';p.write_text(json.dumps(out,indent=2,allow_nan=False));print('FINAL',sha(p),out['gates'],out['primaryPass'],out['grazingSecondaryOppositeMaskNonzero'],flush=True)
