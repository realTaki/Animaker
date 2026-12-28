#!/usr/bin/env python3
"""One source-support-preserving lower carrier reconstruction.
Prior orbital and ear/mouth geometry held. Replace the sampled lower physical
meridian band with individually arc-length parameterized C2 curves through
the existing observed shape support (lower cheek, chin-floor, submandibular
turn, neck). End tangents from actual exterior adjoining guide segments.
All source cameras fixed, no repeated fit or additional mesh faces.
"""
import os
from pathlib import Path
from collections import defaultdict
import numpy as np,json,hashlib,ast,sys,copy,struct
from scipy.spatial import cKDTree
from scipy.interpolate import CubicSpline
BASE=Path(__file__).resolve().parents[4];D=Path(os.environ.get('ANIMAKE_WILLOW_STUDY_DIR',str(BASE/'dist/face-semantic-study')))
sys.path.insert(0,str(BASE/'base/qa'));from strict_crossing_gate import exact
S=.414/350
src='continuous-broad-orbit-full';stem='continuous-jaw-meridians'
old=json.loads((D/(src+'-mesh.json')).read_text());orig=json.loads((D/'continuous-face-features-mesh.json').read_text())[0]
base=json.loads((D/'continuous-base-local-c1-mesh.json').read_text())[0]
P0=np.asarray(base['P'],np.float32).astype(float);F0=np.asarray(base['F'],int)
Fskin=np.asarray(old[0]['F'],int);Pskin=np.asarray(old[0]['P'],np.float32).astype(float);Pskin0=np.asarray(orig['P'],np.float32).astype(float)
assert np.array_equal(Fskin,np.asarray(orig['F'],int))
mp={tuple(q):i for i,q in enumerate(Pskin0)}
# Restore actual current carrier over all real surviving coarse vertices
# (cut aperture vertices may be absent; none are in the edited band).
P=P0.copy()
for i,q in enumerate(P0):
 if tuple(q)in mp:P[i]=Pskin[mp[tuple(q)]]
def mapping(P,F,A,tol=3e-7):
 Q=P[F];tree=cKDTree(Q.mean(1));ix={tuple(p):i for i,p in enumerate(P)};ids=[];weights=[]
 for p in A:
  if tuple(p)in ix:
   v=ix[tuple(p)];ids.append([v,v,v]);weights.append([1.,0.,0.]);continue
  _,cs=tree.query(p,k=min(48,len(F)));best=None
  for i in np.atleast_1d(cs):
   t=Q[i];V=(t[1:]-t[0]).T;v=np.linalg.lstsq(V,p-t[0],rcond=None)[0];b=np.r_[1-v.sum(),v];d=np.linalg.norm(b@t-p)
   if b.min()>=-1e-3 and(best is None or d<best[0]):best=(d,F[i],b)
  assert best is not None and best[0]<tol,('source facet mapping',p,best)
  ids.append(best[1]);weights.append(best[2])
 return np.asarray(ids,int),np.asarray(weights,float)
def norm(P,F):
 Q=P[F];n=np.cross(Q[:,1]-Q[:,0],Q[:,2]-Q[:,0]);N=np.zeros_like(P)
 for j in range(3):np.add.at(N,F[:,j],n)
 ll=np.linalg.norm(N,axis=1);assert ll.min()>1e-15;return N/ll[:,None]
assert len(P)==931
R=P[1:].reshape(31,30,3).copy();N=R.copy()
# Physical support: exact 20 and 29 interface rows; actual visible chin
# floor (24) and throat attachment (27); independently parametric 3D paths,
# no common global vertical row parameter, no rectangular depth fade.
anchors=np.array([20,24,27,29])-1
one=[]
for k in range(30):
 for i in range(19,30):
  v=1+i*30+k;assert tuple(P0[v])in mp
 q=R[:,k];c=q[anchors]
 t=np.r_[0,np.cumsum(np.linalg.norm(np.diff(c,axis=0),axis=1))]
 ta=q[19]-q[18];ta/=np.linalg.norm(ta);tb=q[29]-q[28];tb/=np.linalg.norm(tb)
 sp=CubicSpline(t,c,axis=0,bc_type=((1,ta),(1,tb)))
 # Choose only one sampling budget and policy: equal *physical curve
 # arclength* within every support segment, maintaining exact anchors.
 for j in range(len(t)-1):
  ts=np.linspace(t[j],t[j+1],513);u=sp(ts);ar=np.r_[0,np.cumsum(np.linalg.norm(np.diff(u,axis=0),axis=1))]
  ii=np.arange(anchors[j],anchors[j+1]+1);ww=np.linspace(0,ar[-1],len(ii));tt=np.interp(ww,ar,ts);a=sp(tt);a[0]=c[j];a[-1]=c[j+1];N[ii,k]=a
 one.append({'meridian':k,'originalPolylineLengthMm':float(np.linalg.norm(np.diff(q[19:29],axis=0),axis=1).sum()*1000),'newSampledLengthMm':float(np.linalg.norm(np.diff(N[19:29,k],axis=0),axis=1).sum()*1000)})
P1=np.vstack([P[0],N.reshape(-1,3)]).astype(np.float32).astype(float)
assert np.array_equal(P1[:1+20*30],P[:1+20*30]) and np.array_equal(P1[1+28*30:],P[1+28*30:])
delta=P1-P;md=np.any(delta!=0,axis=1);mv=np.unique(F0[np.any(md[F0],axis=1)]);nmask=np.zeros(len(P),bool);nmask[mv]=True
si,sw=mapping(P0,F0,Pskin0)
deltaSkin=(delta[si]*sw[:,:,None]).sum(1);S1=(Pskin+deltaSkin).astype(np.float32)
N1=(norm(P1,F0)[si]*sw[:,:,None]).sum(1);N1/=np.linalg.norm(N1,axis=1)[:,None]
oldN=np.asarray(old[0]['N'],np.float32);changedN=np.any(nmask[si],axis=1);N1[~changedN]=oldN[~changedN];N1=N1.astype(np.float32)
p=copy.deepcopy(old);p[0]['P']=S1.tolist();p[0]['N']=N1.tolist()
# Actual shared physical eye/mouth/ear seam positions lock; do not recut
# cosmetic regions or hide a geometric defect. This edit cannot touch any
# shared physical vertex or other component.
seam=[]
sk={tuple(q):i for i,q in enumerate(Pskin)}
for a in old[1:11]:
 for q in np.asarray(a['P'],np.float32).astype(float):
  if tuple(q)in sk:seam.append(sk[tuple(q)])
assert np.array_equal(S1[seam],Pskin[seam]), (float(np.linalg.norm(S1[seam]-Pskin[seam],axis=1).max()))
N1[seam]=oldN[seam];p[0]["N"]=N1.tolist();assert np.array_equal(N1[seam],oldN[seam])
def weld(pp):
 P=[];F=[];K={}
 for a in pp:
  ids=[]
  for q in np.asarray(a['P'],np.float32):
   k=tuple(q)
   if k not in K:K[k]=len(P);P.append(q.tolist())
   ids.append(K[k])
  F.extend([[ids[i]for i in t]for t in a['F']])
 return np.asarray(P,float),np.asarray(F,int)
A,I=weld(p[:11]);B,J=weld(p);strict=exact(A,I,np.ones(len(I),bool));strictAll=exact(B,J,np.ones(len(J),bool))
def edges(F):
 E=defaultdict(list)
 for i,f in enumerate(F):
  for a,b in zip(f,np.roll(f,-1)):E[tuple(sorted((int(a),int(b))))].append((i,int(a),int(b)))
 return E
E=edges(I);boundary=sum(len(v)==1 for v in E.values());bad=sum(len(v)>2 or(len(v)==2 and v[0][1:]!=v[1][1:][::-1])for v in E.values())
def facet(P,F):
 q=P[F];n=np.cross(q[:,1]-q[:,0],q[:,2]-q[:,0]);l=np.linalg.norm(n,axis=1);return n/l[:,None],l
u,aa=facet(P,F0);v,bb=facet(P1,F0)
rows={}
for pair,ts in edges(F0).items():
 if len(ts)!=2:continue
 if min(pair)<1+19*30 or max(pair)>=1+29*30:continue
 a,c=ts[0][0],ts[1][0];x,y=[float(np.degrees(np.arccos(np.clip(z[a]@z[c],-1,1))))for z in (u,v)]
 rows[str(pair)]={'edge':list(pair),'semanticLabels':[base['labels'][i]for i in pair],'old':x,'new':y}
ang=np.array([[r['old'],r['new']]for r in rows.values()]);oldA,IA=weld(old[:11]);assert np.array_equal(IA,I)
x,l=facet(oldA,IA);y,m=facet(A,I);dot=(x*y).sum(1)
report={'scope':'One structural C2 3D meridian reconstruction, same source support anchors, same physical indices and prior eye, ear, lip, pigment parts exact. Same sampling budget, no camera changes, no scene adoption; visual and historical source support pending.',
'parentGlbSha256':hashlib.sha256((D/(src+'.glb')).read_bytes()).hexdigest(),'anchorStations':(anchors+1).tolist(),'meridians':30,'editedCarrierP':int(md.sum()),'actualSkinPChanged':int(np.any(S1!=Pskin,axis=1).sum()),'actualSkinNChanged':int(np.any(N1!=oldN,axis=1).sum()),'allOtherPartsExact':p[1:]==old[1:],'exactSharedSkinRimVertices':len(set(seam)),
'maxCarrierMoveMm':float(np.linalg.norm(delta,axis=1).max()*1000),'carrierMinimumFacetDot':float((u*v).sum(1).min()),'carrierMinimumAreaRatio':float((bb/aa).min()),
'physicalMinimumFacetDot':float(dot.min()),'physicalMinimumAreaRatio':float((m/l).min()),'physicalWeldedV':len(A),'physicalT':len(I),'physicalBoundaryEdges':boundary,'physicalBadEdges':bad,'strictPhysicalPairs':strict.tolist(),'strictAllPairs':strictAll.tolist(),
'lowerBandActualEdges':len(ang),'lowerBandOldNewP95Degrees':np.quantile(ang,.95,axis=0).tolist(),'lowerBandOldNewMaxDegrees':ang.max(0).tolist(),'numberEdgesNewOver40':[int((ang[:,0]>40).sum()),int((ang[:,1]>40).sum())],'numberEdgesWorseBy10':int(((ang[:,1]-ang[:,0])>10).sum()),'largestOldLowerEdges':sorted(rows.values(),key=lambda r:-r['old'])[:20],'largestNewLowerEdges':sorted(rows.values(),key=lambda r:-r['new'])[:20],'meridianLengths':one}
(D/(stem+'-receipt.json')).write_text(json.dumps(report,indent=2)+'\n')
(D/(stem+'-mesh.json')).write_text(json.dumps(p,indent=2)+'\n')
b=copy.deepcopy(base);b['P']=P1.tolist();(D/(stem+'-carrier.json')).write_text(json.dumps([b],indent=2)+'\n')
print({k:v for k,v in report.items()if k not in ('meridianLengths','largestOldLowerEdges','largestNewLowerEdges','scope')})
# Strict physical gate and local no flipping. Retain negative evidence if any.
assert not len(strict)and not len(strictAll)and boundary==30 and bad==0 and dot.min()>.5 and (m/l).min()>.1
raw=(D/(src+'.glb')).read_bytes()
def parse(raw):
 n,t=struct.unpack_from('<II',raw,12);assert t==0x4E4F534A;j=json.loads(raw[20:20+n]);off=20+n;l,t=struct.unpack_from('<II',raw,off);assert t==0x004E4942;return j,raw[off+8:off+8+l]
g,buf=parse(raw);buf=bytearray(buf)
pr=g['meshes'][0]['primitives'][0]
for sem,key in [('POSITION','P'),('NORMAL','N')]:
 ai=pr['attributes'][sem];ac=g['accessors'][ai];vw=g['bufferViews'][ac['bufferView']];v=np.ndarray((ac['count'],3),dtype='<f4',buffer=buf,offset=vw.get('byteOffset',0)+ac.get('byteOffset',0),strides=(vw.get('byteStride',12),4));assert np.array_equal(v,np.asarray(old[0][key],np.float32));n=np.asarray(p[0][key],np.float32);v[:]=n
 if 'min'in ac:ac['min']=n.min(0).tolist()
 if 'max'in ac:ac['max']=n.max(0).tolist()
j=json.dumps(g,separators=(',',':')).encode();j+=b' '*((-len(j))%4);b=struct.pack('<4sII',b'glTF',2,12+8+len(j)+8+len(buf))+struct.pack('<II',len(j),0x4E4F534A)+j+struct.pack('<II',len(buf),0x004E4942)+buf
(D/(stem+'.glb')).write_bytes(b);report['actualGlbSha256']=hashlib.sha256(b).hexdigest()
(D/(stem+'-receipt.json')).write_text(json.dumps(report,indent=2)+'\n');print('candidate',report['actualGlbSha256'])
