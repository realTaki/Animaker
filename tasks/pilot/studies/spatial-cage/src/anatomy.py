import json,hashlib,ast,struct
from pathlib import Path
from collections import defaultdict
import numpy as np
from scipy import sparse as sp
from scipy.optimize import lsq_linear
from scipy.ndimage import label,binary_fill_holes
from PIL import Image
import sys
D=Path(__file__).resolve().parent;S=D.parent/'study'
sys.path.insert(0,str(D.parent/'base/qa'))
from strict_crossing_gate import exact
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
base=np.load(D/'candidate.npz');lo=base['controls'];Q=base['quads'];C0=base['high']
# Use the verified exact same original CC operator, independently read-only.
text=(D/'fresh.py').read_text(); f=next(x for x in ast.parse(text).body if isinstance(x,ast.FunctionDef) and x.name=='cc')
exec(ast.get_source_segment(text,f))
C,F=cc(lo,Q);assert np.array_equal(C@lo,C0)
C2,F2=cc(C0,F);P=C2@C0
T=np.concatenate([F2[:,[0,1,2]],F2[:,[0,2,3]]]);U=np.unique(np.sort(np.concatenate([F2[:,[0,1]],F2[:,[1,2]],F2[:,[2,3]],F2[:,[3,0]],F2[:,[0,2]]]),axis=1),axis=0)
H=.34*362/520;SCALE=362.;PIXY=429.;cx=240.;cy=260.
cams=json.loads((S/'cameras.json').read_text())
def mask(a):
 r,g,b=np.array(a,int).transpose(2,0,1);raw=(r-b>14)&(r>115)&(g>75)&(b>55);l,n=label(raw);ct=np.bincount(l.ravel());ct[0]=0;return binary_fill_holes(l==ct.argmax())
def rows(m,ys,lr=None):
 out=[]
 for y in ys:
  a=np.flatnonzero(m[y])
  if len(a)<18:continue
  for k in [0,1] if lr is None else [lr]:out.append((y,float(a[0] if not k else a[-1])+.5,k))
 return out
spec=[('bridge-z',0,.365,.435,.09,.115,.13,2,-.025,.025),
 ('tip-z',0,.264,.443,.075,.095,.12,2,0,.075),
 ('subnose-z',0,.205,.447,.095,.09,.13,2,-.025,.025),
 ('chin-z',0,.04,.36,.20,.105,.19,2,-.055,.055),
 ('chin-y',0,.04,.36,.20,.105,.19,1,-.035,.035),
 ('submental-y',0,.0,.18,.24,.09,.13,1,-.045,.045),
 ('submental-z',0,.0,.18,.24,.09,.13,2,-.05,.05),
 ('throat-z',0,-.045,.055,.17,.085,.15,2,-.04,.08),
 ('throat-y',0,-.045,.055,.17,.085,.15,1,-.04,.04)]
M=np.zeros((len(P),3,len(spec)))
for j,(name,x,y,z,rx,ry,rz,axis,l,h) in enumerate(spec):
 r=np.linalg.norm((P-[x,y,z])/[rx,ry,rz],axis=1)
 t=np.maximum(1-r,0);phi=t**4*(4*r+1)
 M[:,axis,j]=phi
# Preserve actual exact open boundary, not only the lower epsilon.
ed=defaultdict(list)
for k,f in enumerate(T):
 for a,b in zip(f,np.roll(f,-1)):ed[tuple(sorted([a,b]))].append((k,a,b))
bd=sorted({a for e,v in ed.items()if len(v)==1 for a in e})
assert np.count_nonzero(M[bd])==0
def support(p,ya,y):
 a=np.deg2rad(ya);r=np.array([np.cos(a),0,-np.sin(a)])
 xp=p@r*SCALE+cx;yp=PIXY-p[:,1]*SCALE
 aa,bb=yp[U[:,0]],yp[U[:,1]];q=np.flatnonzero((np.minimum(aa,bb)<=y+.5)&(np.maximum(aa,bb)>y+.5))
 if not len(q):return []
 e=U[q];t=(y+.5-yp[e[:,0]])/(yp[e[:,1]]-yp[e[:,0]]);xs=xp[e[:,0]]*(1-t)+xp[e[:,1]]*t;res=[]
 for k in [np.argmin(xs),np.argmax(xs)]:
  a0,b0=e[k];tt=t[k];gradient=(M[a0]*(1-tt)+M[b0]*tt)
  slope=np.clip((xp[b0]-xp[a0])/(yp[b0]-yp[a0]),-3,3)
  grad=r.copy();grad[1]=slope
  res.append((float(xs[k]),grad@gradient))
 return res
# Calibrate new obliques only from upper support with frozen baseline.
s0=json.loads((S/'baseline-source-contour.json').read_text());s=s0['scale'];dx,dy=s0['translation']
newcams=[]
def registered(f,yaw):
 dxx=dx-12*np.sin(np.deg2rad(yaw));return Image.open(S/f'source-frame-{f:03}.png').convert('RGB').transform((480,520),Image.Transform.AFFINE,(1/s,0,-dxx/s,0,1/s,-dy/s),resample=Image.Resampling.BILINEAR,fillcolor=(192,194,196))
for f,a,b in [(302,-89,-40),(433,40,89)]:
 raw=mask(registered(f,0)); rr=rows(raw,range(90,236,6))
 scored=[]
 for ya in np.arange(a,b+.1,.5):
  # analytic same depth-origin image translation; actual rerendered chosen source below
  dx0=-12*np.sin(np.deg2rad(ya));err=[]
  for y,tx,k in rr:
   z=support(P,ya,y)
   if z:err.append(abs(z[k][0]-(tx+dx0)))
  scored.append((float(np.mean(err)),float(ya)))
 best=min(scored);pl=[ya for err,ya in scored if err<=best[0]+.5]
 newcams.append({'frame':f,'yaw':best[1],'upperContourMAE':best[0],'within0p5PxYawSpan':[min(pl),max(pl)],'sourcePixelHash':sha(S/f'source-frame-{f:03}.png')})
 registered(f,best[1]).save(D/f'anatomy-source-{f:03}.png')
(D/'anatomy-camera-freeze.json').write_text(json.dumps(newcams,indent=2)+'\n')
print(newcams,flush=True)
# Fixed source profile rows, near side only; anatomy landmarks actually visible.
ys=[300,318,326,333,339,350,404,414,421,427,435,442]
fit=[]
for i in (2,4):
 m=mask(Image.open(D/f'source-{i}.png'))
 fit +=[(str(i),cams[i]['yaw'],y,tx,k,1.0) for y,tx,k in rows(m,ys,1 if i==2 else 0)]
for q in newcams:
 m=mask(Image.open(D/f'anatomy-source-{q["frame"]:03}.png'))
 fit +=[(str(q['frame']),q['yaw'],y,tx,k,.35) for y,tx,k in rows(m,[318,326,333,339,414,421,427,435],1 if q['yaw']<0 else 0)]
m=mask(Image.open(D/'source-0.png'))
fit +=[('0',0,y,tx,k,.65) for y,tx,k in rows(m,[404,414,421,427])]
(D/'anatomy-observations.json').write_text(json.dumps(fit,indent=2)+'\n')
params=np.zeros(len(spec));bounds=np.array([[z[-2],z[-1]] for z in spec]); hist=[]
def deformed(v):return P+np.einsum('vij,j->vi',M,v)
def metric(p,rows):
 e=[];g={}
 for name,ya,y,tx,k,w in rows:
  a=support(p,ya,y)
  if not a:continue
  er=abs(a[k][0]-tx);e.append(er);g.setdefault(name,[]).append(er)
 return {'allMAE':float(np.mean(e)),'count':len(e),'perImage':{k:{'mae':float(np.mean(v)),'count':len(v)} for k,v in g.items()}}
initial=metric(P,fit)
for j in range(5):
 p=deformed(params);A=[];b=[]
 for name,ya,y,tx,k,w in fit:
  a=support(p,ya,y)
  if not a:continue
  px,J=a[k];A.append(J*np.sqrt(w));b.append((tx-px)/SCALE*np.sqrt(w))
 A=np.vstack([A,.19*np.eye(len(spec))]);b=np.r_[b,-.19*params]
 d=lsq_linear(A,b,bounds=(bounds[:,0]-params,bounds[:,1]-params),tol=1e-10,max_iter=150).x
 params+=.8*d
 hist.append({'iteration':j+1,'params':params.tolist(),'fit':metric(deformed(params),fit)})
 print(hist[-1],flush=True)
p=deformed(params);assert np.array_equal(P[bd],p[bd])
np.savez(D/'anatomy-candidate.npz',base=P,candidate=p,triangles=T,params=params,controls=lo,quads=Q)
lock={'protocol':sha(D/'anatomy-protocol.md'),'driver':sha(__file__),'baseline':sha(D/'candidate.npz'),'camera':sha(D/'anatomy-camera-freeze.json'),'observations':sha(D/'anatomy-observations.json'),'candidate':sha(D/'anatomy-candidate.npz'),'initial':initial,'history':hist,'fields':[{'name':v[0],'center':list(v[1:4]),'radii':list(v[4:7]),'axis':v[7],'bounds':list(v[8:]),'value':float(params[i])}for i,v in enumerate(spec)]}
(D/'anatomy-freeze.json').write_text(json.dumps(lock,indent=2)+'\n')
# Art and regression postfreeze, no correction.
def general(i):
 m=mask(Image.open(D/f'source-{i}.png'));rr=[]
 for y in range(73,426,6):
  if i in (0,3) and 258<=y<=351:continue
  if i in (1,5) and 265<=y<=345:continue
  rr+=rows(m,[y])
 return [(str(i),cams[i]['yaw'],y,tx,k,1)for y,tx,k in rr]
side=[a for a in fit if a[0] in ['2','4']]
reg={str(i):{'initial':metric(P,general(i)),'candidate':metric(p,general(i))}for i in range(6)}
def world(q):return (q*H+[0,1.554-(PIXY-cy)/SCALE*H,-.006]).astype(np.float32)
def metrics(q):
 w=world(q);t=w[T].astype(float);nr=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]);a=np.linalg.norm(nr,axis=1);nm=nr/a[:,None]
 di=[]
 for e,v in ed.items():
  if len(v)!=2:continue
  mid=q[list(e)].mean(0)
  if abs(mid[0])<.29 and .1<mid[1]<.50 and mid[2]>.10:
   di.append(np.degrees(np.arccos(np.clip(nm[v[0][0]]@nm[v[1][0]],-1,1))))
 pairs=exact(w.astype(float),T,np.ones(len(T),bool))
 return {'V':len(q),'T':len(T),'boundaryVertices':len(bd),'strict':len(pairs),'strictPairs':np.asarray(pairs).tolist(),'minArea2World':float(a.min()),'midfaceNormalTurns':{'count':len(di),'p95':float(np.percentile(di,95)),'max':float(np.max(di)),'over40':int(np.sum(np.array(di)>40))}},nm,nr
A,Na,nra=metrics(P);B,Nb,nrb=metrics(p);dot=np.sum(Na*Nb,axis=1)
side0=metric(P,side);side1=metric(p,side)
res={'scope':'same frozen original low spatial cage and same CC2 topology, actual source silhouette only; no anatomy ground truth',
 'baseline':A,'candidate':B,'normalDotMin':float(dot.min()),'negativeFaceNormals':int(np.sum(dot<=0)),
 'changedVertices':int(np.sum(np.linalg.norm(p-P,axis=1)>1e-12)),'maxPhysicalMm':float(H*1000*np.linalg.norm(p-P,axis=1).max()),
 'sideLocal':{'before':side0,'after':side1,'gain':1-side1['allMAE']/side0['allMAE']},'regression':reg,
 'gates':{'sideLocal20Percent':side1['allMAE']<=.8*side0['allMAE'],'twoOriginalObliquesNoRegress0p75':all(reg[str(i)]['candidate']['allMAE']<=reg[str(i)]['initial']['allMAE']+.75 for i in [1,5]),'physical':B['strict']==0 and np.all(dot>0) and B['minArea2World']>1e-12}}
(D/'anatomy-result.json').write_text(json.dumps(res,indent=2)+'\n')
print(json.dumps(res,indent=2),flush=True)
def pack(name,p,nr):
 w=world(p);ns=np.zeros_like(w,dtype=float)
 for k in range(3):np.add.at(ns,T[:,k],nr)
 ns=(ns/np.linalg.norm(ns,axis=1)[:,None]).astype(np.float32)
 B=bytearray();bv=[];acc=[]
 def put(a,ty,typ,target):
  B.extend(b'\0'*((-len(B))%4));i=len(bv);off=len(B);v=np.ascontiguousarray(a).tobytes();B.extend(v);bv.append({'buffer':0,'byteOffset':off,'byteLength':len(v),'target':target});d={'bufferView':i,'componentType':ty,'count':len(a),'type':typ}
  if not i:d.update(min=w.min(0).tolist(),max=w.max(0).tolist())
  acc.append(d)
 put(w.astype('<f4'),5126,'VEC3',34962);put(ns.astype('<f4'),5126,'VEC3',34962);put(T.astype('<u4').ravel(),5125,'SCALAR',34963)
 doc={'asset':{'version':'2.0','generator':'Animake original spatial cage C2 anatomy'},'scene':0,'scenes':[{'nodes':[0,1]}],'nodes':[{'name':'Face','mesh':0},{'name':'Head','translation':[0,1.446,-.006]}], 'meshes':[{'name':'Face','primitives':[{'attributes':{'POSITION':0,'NORMAL':1},'indices':2,'material':0}]}], 'materials':[{'name':'NeutralSkin','pbrMetallicRoughness':{'baseColorFactor':[.72,.47,.36,1],'metallicFactor':0,'roughnessFactor':.88},'doubleSided':True}], 'buffers':[{'byteLength':len(B)}],'bufferViews':bv,'accessors':acc}
 j=json.dumps(doc,separators=(',',':')).encode();j+=b' '*((-len(j))%4);B.extend(b'\0'*((-len(B))%4));(D/name).write_bytes(struct.pack('<III',0x46546c67,2,12+8+len(j)+8+len(B))+struct.pack('<II',len(j),0x4e4f534a)+j+struct.pack('<II',len(B),0x004e4942)+B)
pack('anatomy-baseline.glb',P,nra);pack('anatomy.glb',p,nrb);print('actual GLBs',sha(D/'anatomy-baseline.glb'),sha(D/'anatomy.glb'))
