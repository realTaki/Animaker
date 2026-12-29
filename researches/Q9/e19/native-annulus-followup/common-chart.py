"""Two observed exact native cuff loops -> common arc-length ruled native chart.
No source target interior, context, held, or nearest-source target geometry accessed.
"""
from pathlib import Path
import numpy as np,json,hashlib,time,sys,collections
D=Path(__file__).parent;R=Path('${ANIMAKE_HISTORICAL_REPO_ROOT}');sys.path.insert(0,str(R/'base/qa'));from strict_crossing_gate import exact
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();T=time.monotonic()
obs=np.load(D/'observation/rim-rig.npz');A0=obs['rim0'];B0=obs['rim1'];assert len(A0)==25 and len(B0)==11
# Most dorsal Y (deterministic first index); preserve actual directed rim, reverse distal cycle for longitudinal continuation.
I=np.roll(np.arange(len(A0)),-np.argmax(A0[:,1]));J=np.arange(len(B0))[::-1];J=np.roll(J,-np.argmax(B0[J,1]));A=A0[I];B=B0[J]
def phase(P):
 seg=np.linalg.norm(np.roll(P,-1,axis=0)-P,axis=1)
 assert np.all(seg>1e-9)
 return np.r_[0,np.cumsum(seg)]/seg.sum()
def interp(P,t):
 f=phase(P);K=np.searchsorted(f,t,side='right')-1;K=np.maximum(0,np.minimum(len(P)-1,K));u=(t-f[K])/(f[K+1]-f[K]);return P[K]+u[:,None]*(P[(K+1)%len(P)]-P[K])
def zipstrip(i,j,ph0,ph1):
 # Both cycles same angular orientation (actual boundary directions opposite at two ends).
 # Deterministic monotone station progression, never polar-sort original points.
 n,m=len(i),len(j);a=b=0;out=[]
 while a<n or b<m:
  ai=i[a%n];bj=j[b%m]
  if a<n and (b>=m or ph0[a+1]<=ph1[b+1]):
   out.append([ai,i[(a+1)%n],bj]);a+=1
  else:
   out.append([ai,j[(b+1)%m],bj]);b+=1
 return out
t=np.arange(18)/18;ps=[A];ph=[phase(A)]
for k in range(1,6):
 u=k/6;ps.append((1-u)*interp(A,t)+u*interp(B,t));ph.append(np.linspace(0,1,19))
ps.append(B);ph.append(phase(B));ix=np.r_[0,np.cumsum([len(q)for q in ps])];P=np.vstack(ps);F=np.asarray([f for k in range(len(ps)-1)for f in zipstrip(np.arange(ix[k],ix[k+1]),np.arange(ix[k+1],ix[k+2]),ph[k],ph[k+1])],int)
assert P.shape==(126,3) and F.shape==(216,3)
# Verify exact directed original shared topology, not just welded positions.
edges=collections.defaultdict(list)
for k,f in enumerate(F):
 for a,b in zip(f,np.roll(f,-1)):edges[tuple(sorted((int(a),int(b))))].append((int(a),int(b),k))
bd={e:v[0]for e,v in edges.items()if len(v)==1};assert len(bd)==36 and all(len(v)<=2 for v in edges.values())and all(v[0][:2]==tuple(reversed(v[1][:2]))for v in edges.values()if len(v)==2)
for ring,step in [(np.arange(25),1),(np.arange(115,126),-1)]:
 for a,b in zip(ring,np.roll(ring,-step)):assert bd[tuple(sorted((a,b)))][:2]==(a,b)
cr=np.cross(P[F[:,1]]-P[F[:,0]],P[F[:,2]]-P[F[:,0]]);area=np.linalg.norm(cr,axis=1);assert area.min()>1e-8
own=exact(P,F,np.ones(len(F),bool));assert len(own)==0,'common source-rim-only ruled prior self-crosses'
# Common actual boundary raw skin, normalized only to standard glTF semantics.
boundary=np.r_[np.arange(25),np.arange(115,126)];interior=np.arange(25,115)
Wraw=np.vstack([obs['W0'][I],obs['W1'][J]]);Wb=Wraw/Wraw.sum(1,keepdims=True)
adj=[set()for _ in P]
for a,b in edges:adj[a].add(b);adj[b].add(a)
L=np.eye(len(P))
for i,v in enumerate(adj):L[i,sorted(v)]=-1/len(v)
Wi=np.linalg.solve(L[interior][:,interior],-L[interior][:,boundary]@Wb);assert Wi.min()>-1e-10
Wi=np.maximum(Wi,0);J4=np.argsort(-Wi,axis=1,kind='stable')[:,:4];WW=np.zeros_like(Wi);np.put_along_axis(WW,J4,np.take_along_axis(Wi,J4,axis=1),axis=1);lost=1-WW.sum(1);WW/=WW.sum(1,keepdims=True)
W=np.zeros((len(P),Wraw.shape[1]));W[boundary]=Wb;W[interior]=WW
# Direction bases from actual common ruled prior; A radial-only, B full XYZ.
rad=np.zeros((len(P),3));forring=[]
for k in range(1,6):
 i=np.arange(ix[k],ix[k+1]);C=P[i].mean(0);r=P[i]-C;r[:,0]=0;rad[i]=r/np.linalg.norm(r,axis=1,keepdims=True);forring.append(float(np.min(np.linalg.norm(r,axis=1))))
# Shared actual observed exterior tangents, reorder by original native physical edge mapping.
ex=np.load(D/'observation/exterior-tangents.npz');n=np.array(ex['exteriorNormal']);qual=ex['qualified'];Trows=[];act=[]
for k,(seq,base,count)in enumerate(((I,0,25),(J,115,11))):
 for j in range(count):
  a=seq[j];b=seq[(j+1)%count];old=a if (a+1)%count==b else b;oid=old+(0 if k==0 else 25)
  if not qual[oid]:continue
  v0=base+j;v1=base+(j+1)%count;fk=bd[tuple(sorted((v0,v1)))][2];third=next(i for i in F[fk]if i not in (v0,v1));assert third in interior
  Trows.append([v0,v1,third]);act.append(n[oid])
assert len(Trows)==36
np.savez_compressed(D/'common-chart.npz',P=P,F=F,W=W,boundary=boundary,interior=interior,rawBoundaryW=Wraw,rim0ObservedOrder=I,rim1ObservedOrder=J,radial=rad,L=L,tangentEdges=np.asarray(Trows),tangentNormals=np.asarray(act),ringOffsets=ix)
qual={'actualCommonT':len(F),'actualCommonV':len(P),'boundaryCounts':[25,11],'ringCounts':[25,18,18,18,18,18,11],'actualExactNativeBoundaryMaxPositionM':float(max(abs(P[:25]-A).max(),abs(P[115:]-B).max())),'actualBoundaryRawWeightNormalizeMaxDelta':float(abs(Wraw-Wb).max()),'actualInteriorMaxTop4TruncatedMass':float(lost.max()),'actualInitialOwnStrict':len(own),'actualInitialMinDoubleAreaMm2':float(area.min()*1e6),'actualMinRadialSupportMm':min(forring)*1000,'actualAll36DirectedRimCorrect':True,'actualTrueExteriorTangentEquationCount':len(Trows),'chartSHA256':sha(D/'common-chart.npz'),'scope':'Actual ordered cuff arc length/ruled chart only. Same source-assisted exact native rim and harmonic native weight interpolation, common topology fixed before all fitting. No actual target interior or held data. A radial direction in transverse YZ from common actual rim prior; B full displacement.' ,'elapsedSeconds':time.monotonic()-T}
(D/'common-chart-qualification.json').write_text(json.dumps(qual,indent=2)+'\n');print(json.dumps(qual,indent=2))
