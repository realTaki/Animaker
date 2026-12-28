"""Single deterministic semantic C0→C1 low cage solve, exact same topology.
Source support intervals and ordered visible profile arcs; no camera fitting."""
from pathlib import Path
import os,sys,json,hashlib,collections,struct
import numpy as np
from PIL import Image
D=Path(__file__).resolve().parent;PARENT=Path(os.environ.get('MANJU_C0_DIR',str(D.parent))).resolve()
S=Path(os.environ.get('MANJU_SOURCE_STUDY','/workspace/animaker-manju-model62/dist/manju-study'))
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert sha(PARENT/'cameras.json')=='23438606d2fd1187ddcbf34fbfe6bd8494831c5384c9d5baece0cd000f4191ef'
assert sha(PARENT/'native-low.glb')=='8202b575e233c8b562f63ce40a024eca44fd2409e38d30a967f7e755bbd65a3a'
assert sha(PARENT/'native-cc1.glb')=='b6f907e08b9c625a92113a3265d617ddd592b960af26f49f81b9c37d75c24e9f'
assert sha(PARENT/'low-cage.json')=='718114aa0c3ece8a0dbadb951df4db0bc97a810c8ab5c0e1368b9171d6315eb1'
C=json.loads((D/'controls.json').read_text());cams=json.loads((PARENT/'cameras.json').read_text())['frames']
cage=json.loads((PARENT/'low-cage.json').read_text());P0=np.array(cage['positionsH']);Q=np.array(cage['quads'],int);G=np.array(cage['sourceCubeGrid'],int);root=np.array(cage['neckRootIDs']);rootset=set(root);glookup={tuple(g):i for i,g in enumerate(G)}
baseids=np.arange(len(G)+len(root),len(P0));assert len(P0)==409 and Q.shape==(400,4)
def edof(q):
 d=collections.defaultdict(list)
 for i,a in enumerate(q):
  for u,v in zip(a,np.roll(a,-1)):d[tuple(sorted((int(u),int(v))))].append((i,int(u),int(v)))
 return d
# Preserve the exact original CC computation/order; generalized linear basis.
def cc(P,Q):
 ed=edof(Q);fk=P[Q].mean(1);Ekeys=list(ed);eid={k:i for i,k in enumerate(Ekeys)};ep=[]
 incE=collections.defaultdict(list);incF=collections.defaultdict(list);bd=collections.defaultdict(list)
 for key,v in ed.items():
  a,b=key;incE[a].append(key);incE[b].append(key)
  p=(P[a]+P[b])/2
  if len(v)==2:p=(P[a]+P[b]+fk[v[0][0]]+fk[v[1][0]])/4
  else:bd[a].append(b);bd[b].append(a)
  ep.append(p)
 for fi,q in enumerate(Q):
  for a in q:incF[a].append(fi)
 old=[]
 for i,p in enumerate(P):
  if i in bd:
   assert len(bd[i])==2;old.append(.75*p+.125*P[bd[i]].sum(0))
  else:
   k=len(incE[i]);assert k==len(incF[i]);F=fk[incF[i]].mean(0);R=np.array([(P[a]+P[b])/2 for a,b in incE[i]]).mean(0)
   old.append((F+2*R+(k-3)*p)/k)
 v=np.vstack([old,ep,fk]);f=[]
 for fi,q in enumerate(Q):
  for i,a in enumerate(q):
   b=q[(i+1)%4];z=q[(i-1)%4]
   f.append([a,len(P)+eid[tuple(sorted((int(a),int(b))))],len(P)+len(ep)+fi,len(P)+eid[tuple(sorted((int(z),int(a))))]])
 return v,np.array(f,int)
V0,FQ=cc(P0,Q);old=np.load(PARENT/'native-mesh.npz');assert np.array_equal(V0.astype('float32'),old['evalP']) and np.array_equal(FQ,old['evalQ'])
M,_=cc(np.eye(len(P0)),Q);assert np.max(abs(M@P0-V0))<2e-14
F=FQ[:,[0,1,2,0,2,3]].reshape(-1,3)
E=edof(F);edges=np.asarray(list(E),int)
di_e=np.array([e for e,v in E.items()if len(v)==2]);di_faces=np.array([[v[0][0],v[1][0]]for e,v in E.items()if len(v)==2])
loc=V0[di_e].mean(1);throat=(loc[:,1]<.13)&(loc[:,1]>-.03)&(loc[:,2]>.04)
def dihedral(P):
 n=np.cross(P[F[:,1]]-P[F[:,0]],P[F[:,2]]-P[F[:,0]]);n/=np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1e-25)
 return np.degrees(np.arccos(np.clip(np.sum(n[di_faces[:,0]]*n[di_faces[:,1]],axis=1),-1,1)))
def smooth(x,a,b):
 q=np.clip((x-a)/(b-a),0,1);return q*q*(3-2*q)
def unit(x):return x/np.linalg.norm(x)
# Exact predeclared compact semantic low bases; root and neck fixed from
# jaw/nose/chin bases, only explicit throat rail edits may move those rows.
B=np.zeros((4,len(P0),3));x,y,z=P0.T;head=np.arange(len(P0))<len(G);head[root]=False
for i,(cy,r) in enumerate(zip(C['jawCentersYH'],C['jawSupportRadiiH'])):
 t=np.clip(1-((y-cy)/r)**2,0,1)**2
 B[i,:,0]=np.sign(x)*t*smooth(abs(x),*C['jawLateralSmoothRangeH'])*smooth(z,*C['jawAnteriorSmoothRangeZH'])*head
for i,(a,b,c) in enumerate(G):
 if c==4:B[2,i,2]=C['noseQYWeight'].get(str(b),0)*C['noseQXWeight'].get(str(abs(a)),0)
 if b==-4:B[3,i,2]=C['chinQZWeight'].get(str(c),0)*C['chinQXWeight'].get(str(abs(a)),0)
B[:,root]=0;B[:,len(G):]=0
rails=[]
for rid,w in zip(C['anteriorRootIDs'],C['anteriorMeridianFeather']):
 gx,gy,gz=G[rid];assert (gy,gz)==(-4,2)
 A=glookup[(gx,-4,3)];N1=len(G)+int(np.where(root==rid)[0][0]);N2=N1+len(root)
 # Outward root chord and actual source nearly horizontal underchin
 # ray; low lower neck rail provides fixed distal tangent.
 v0=np.array([P0[rid,0]-P0[A,0],-C['anteriorTangentYOverZ']*abs(P0[rid,2]-P0[A,2]),P0[rid,2]-P0[A,2]])
 t0=unit(v0);t1=unit(P0[N2]-P0[N1]);rails.append((A,rid,N1,N2,w,t0,t1))
allowed=np.any(B!=0,axis=(0,2))
for A,rid,N1,N2,w,_,_ in rails:allowed[[rid,N1]]=True
assert not allowed[baseids].any() and not allowed[y>.32].any()
def cubic(a,b,c,d,t):return (1-t)**3*a+3*t*(1-t)**2*b+3*t*t*(1-t)*c+t**3*d
def low(theta):
 p=P0+np.einsum('i,ivj->vj',theta[:4],B)
 for A,rid,N1,N2,w,t0,t1 in rails:
  a=p[A];d=P0[N2];b=a+theta[4]*t0;c=d-theta[5]*t1
  for i,t in zip([rid,N1],C['meridianCubicStations']):p[i]=P0[i]+w*(cubic(a,b,c,d,t)-P0[i])
 assert np.array_equal(p[~allowed],P0[~allowed]);return p
# Exact source only acquisition of four fitted frames. No held reads.
def src_mask(f,skin=False):
 r=cams[str(f)];p=S/'source'/f'{"skin"if skin else "whole"}-f{f:03}.png';digest=r['skinMaskSha256'if skin else 'wholeMaskSha256'];assert sha(p)==digest
 return np.asarray(Image.open(p).convert('L'))>127
def points_at_y(mask,r,Y):
 row=int(round(180+264*(r['centerY']-Y)));s=np.flatnonzero(mask[row]);return float(s[-1]-s[0])
jawSource=[]
for Y in C['jawSourceHeightH']:
 v=[points_at_y(src_mask(f),cams[str(f)],Y)for f in (0,138)]
 jawSource.append({'YH':Y,'pairedObservedWidthsPx':v,'intervalPx':[min(v)-C['jawIntervalPaddingPx'],max(v)+C['jawIntervalPaddingPx']]})
def source_curve(f,region):
 r=cams[str(f)];mk=src_mask(f,True);lo,hi=C['curveRegionsH'][region];sgn=-1 if r['yaw']>0 else 1
 y0=int(np.ceil(180+264*(r['centerY']-hi)));y1=int(np.floor(180+264*(r['centerY']-lo)));pts=[]
 for row in range(y0,y1):
  xx=np.flatnonzero(mk[row]);assert len(xx)
  xe=xx[0] if sgn==-1 else xx[-1]+1;u=sgn*(xe-r['centerX'])
  a=[u,264*r['centerY']+180-row];b=[u,264*r['centerY']+180-(row+1)]
  pts.extend([a,b])
 # Horizontal connectors between actual adjacent foreground outer pixel-cell
 # edges, not inventing a shared fixed-Y nose/neck point.
 p=np.asarray(pts,float);p=p[np.r_[True,np.any(np.diff(p,axis=0)!=0,axis=1)]]
 rec={'frame':f,'region':region,'sourcePixelCellEdgePathAnteriorPx_YHtimes264':p.tolist(),'sourceRows':[y0,y1-1],'direction':sgn,'apparentMaxAnteriorPixel_YH':(p[np.argmax(p[:,0])]/[1,264]).tolist(),'scope':'Visible anterior skin-mask outer pixel path; extrema slip across views; not fixed XYZ identities.'}
 return p,rec
arcs=[];arcRec=[]
for f in (86,176):
 for region in ('nose','chin','throat'):
  p,rec=source_curve(f,region);arcs.append((f,region,p));arcRec.append(rec)
obs={'camerasSHA256':sha(PARENT/'cameras.json'),'sourceFitFrames':[0,138,86,176],'jawSections':jawSource,'orderedObservedSourceArcs':arcRec,'earUnknownAndCameraNote':'Same actual frozen source registration, source opposition p95 9/5.08/12.12px independently prior. Source profile apparent nose apex and abrupt chin-throat extremes are view-dependent. Source skin masks actual selected visible sectors, no new matching landmark truth.'}
(D/'local-observations.json').write_text(json.dumps(obs,indent=2)+'\n')
# Evaluate exact cross-section intersection along actual triangulated
# evaluated geometry; projected supports are not fixed point identities.
def section_coords(V,Y):
 a=V[edges[:,0]];b=V[edges[:,1]];dy=b[:,1]-a[:,1];t=np.divide(Y[:,None]-a[:,1],dy[None,:],out=np.zeros((len(Y),len(edges))),where=abs(dy)[None,:]>1e-14)
 ok=(abs(dy)[None,:]>1e-14)&(t>=-1e-10)&(t<=1+1e-10)
 x=a[:,0]+t*(b[:,0]-a[:,0]);z=a[:,2]+t*(b[:,2]-a[:,2]);return x,z,ok
def width(V,Y):
 x,z,ok=section_coords(V,np.array(Y));return 264*(np.max(np.where(ok,x,-np.inf),axis=1)-np.min(np.where(ok,x,np.inf),axis=1))
def profile(V,f,p):
 r=cams[str(f)];theta=np.radians(r['yaw']);sgn=-1 if r['yaw']>0 else 1
 hi=p[0,1];lo=p[-1,1];n=int(np.ceil((hi-lo)/C['profileYSamplingPx']))+1;Y=np.linspace(hi,lo,n)/264
 x,z,ok=section_coords(V,Y);U=264*np.max(np.where(ok,sgn*(x*np.cos(theta)-z*np.sin(theta)),-np.inf),axis=1)
 assert np.isfinite(U).all();return np.c_[U,Y*264]
def sample(path,N):
 d=np.r_[0,np.cumsum(np.linalg.norm(np.diff(path,axis=0),axis=1))];v=np.linspace(0,d[-1],N)
 return np.c_[np.interp(v,d,path[:,0]),np.interp(v,d,path[:,1])]
def distances(points,path):
 A=path[:-1];B=path[1:];d=B-A;p=points[:,None,:];l2=np.sum(d*d,axis=1);t=np.clip(np.divide(np.sum((p-A)*d,axis=2),l2[None,:],out=np.zeros((len(points),len(d))),where=l2[None,:]>1e-15),0,1)
 return np.sqrt(np.min(np.sum((p-(A+t[:,:,None]*d))**2,axis=2),axis=1))
def arc_dist(V,f,reg,p):
 q=profile(V,f,p);n=C['arcUniformSamples'];d0=distances(sample(p,n),q);d1=distances(sample(q,n),p);return np.r_[d0,d1],q
def measure(V):
 w=width(V,C['jawSourceHeightH']);wout=[]
 for j,v in zip(jawSource,w):
  lo,hi=j['intervalPx'];wout.append({'YH':j['YH'],'actualSectionWidthPx':float(v),'pairedIntervalPx':j['intervalPx'],'intervalDistancePx':float(max(lo-v,0,v-hi))})
 aout=[]
 for f,reg,p in arcs:
  d,q=arc_dist(V,f,reg,p);aout.append({'frame':f,'region':reg,'symmetricArcDistancePx':float(d.mean()),'sourceToActualMeanPx':float(d[:len(d)//2].mean()),'actualToSourceMeanPx':float(d[len(d)//2:].mean()),'actualSectionProfilePx_YHtimes264':q.tolist()})
 a=dihedral(V);return {'jaw':wout,'profileArcs':aout,'fixedOriginalThroatEdgeCount':int(throat.sum()),'fixedOriginalThroatP95Degrees':float(np.percentile(a[throat],95)),'fixedOriginalThroatAbove40':int((a[throat]>40).sum()),'allAbove40':int((a>40).sum()),'allOutsideThroatAbove40':int((a[~throat]>40).sum())}
oldMeasure=measure(V0)
# Precomputed real CC response exact for linear combination; same original
# CC implementation used final rebuild, not fitting deformed high vertices.
mi=np.array(C['minimum']);ma=np.array(C['maximum']);ini=np.array(C['initial']);u0=(ini-mi)/(ma-mi);calls=0;ledger=[]
def residual(u):
 global calls
 if calls>=C['optimizerMaxActualCalls']:raise RuntimeError('budget exceeded')
 calls+=1;p=low(mi+(ma-mi)*u);V=M@p
 # Jaw interval residual on actual section width; profile arc all source-only.
 w=width(V,C['jawSourceHeightH']);rr=[]
 for v,j in zip(w,jawSource):
  lo,hi=j['intervalPx'];rr.append((v-np.clip(v,lo,hi))*np.sqrt(C['lossWeights']['jaw']))
 for f,reg,a in arcs:
  d,_=arc_dist(V,f,reg,a);rr.extend(d*np.sqrt(C['lossWeights'][reg+'Arc']/len(d)))
 ang=dihedral(V);rr.extend(np.maximum(ang[throat]-20,0)*np.sqrt(C['lossWeights']['physicalThroatAngle']/throat.sum()))
 rr.extend((u-u0)*np.sqrt(C['lossWeights']['regularize']))
 r=np.asarray(rr);assert np.isfinite(r).all();ledger.append({'call':calls,'parameters':(mi+(ma-mi)*u).tolist(),'sumSquaredResidual':float(r@r)})
 return r
def solve():
 x=u0.copy();r=residual(x);lam=.12;steps=[]
 for it in range(6):
  if calls+len(x)+1>C['optimizerMaxActualCalls']:break
  jac=[]
  for j in range(len(x)):
   h=min(.018,1-x[j]);h=h if h>.003 else -min(.018,x[j]);p=x.copy();p[j]+=h;jac.append((residual(p)-r)/h)
  J=np.stack(jac,axis=1);delta=-np.linalg.solve(J.T@J+lam*np.eye(len(x)),J.T@r);delta*=min(1,.45/max(abs(delta).max(),1e-12));old=float(r@r);accept=False
  for a in (1,.5):
   if calls>=C['optimizerMaxActualCalls']:break
   q=np.clip(x+a*delta,0,1);s=residual(q)
   if float(s@s)<old-1e-8:x=q;r=s;accept=True;break
  steps.append({'iteration':it,'accepted':accept,'currentLoss':float(r@r),'calls':calls});lam=lam*.7 if accept else lam*4
  if not accept and lam>3:break
 return mi+(ma-mi)*x,steps
def glb_write(path,P,Q,name):
 P=P.astype('<f4');T=Q[:,[0,1,2,0,2,3]].reshape(-1,3).astype('<u4');n=np.zeros_like(P.astype(float));t=P.astype(float)[T];cr=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0])
 for i in range(3):np.add.at(n,T[:,i],cr)
 N=(n/np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1e-30)).astype('<f4');blob=bytearray();views=[];acs=[]
 for a,k,target,ctype in [(P,'VEC3',34962,5126),(N,'VEC3',34962,5126),(T.reshape(-1,1),'SCALAR',34963,5125)]:
  blob.extend(b'\0'*(-len(blob)%4));v=len(views);views.append(dict(buffer=0,byteOffset=len(blob),byteLength=a.nbytes,target=target));blob.extend(a.tobytes());acs.append(dict(bufferView=v,componentType=ctype,count=len(a),type=k,min=a.min(0).tolist(),max=a.max(0).tolist()))
 js={'asset':{'version':'2.0','generator':'Animake Manju original connected same-cage semantic repair'},'scene':0,'scenes':[{'nodes':[0]}],'nodes':[{'mesh':0,'name':name}],'meshes':[{'name':name,'primitives':[{'attributes':{'POSITION':0,'NORMAL':1},'indices':2,'material':0,'mode':4}],'extras':{'actualQuadCount':len(Q)}}],'materials':[{'name':'neutral_clay','pbrMetallicRoughness':{'baseColorFactor':[.68,.60,.52,1.],'metallicFactor':0,'roughnessFactor':.88}}],'bufferViews':views,'accessors':acs,'buffers':[{'byteLength':len(blob)}]}
 blob.extend(b'\0'*(-len(blob)%4));js['buffers'][0]['byteLength']=len(blob);j=json.dumps(js,separators=(',',':')).encode();j+=b' '*(-len(j)%4)
 Path(path).write_bytes(struct.pack('<4sII',b'glTF',2,28+len(j)+len(blob))+struct.pack('<I4s',len(j),b'JSON')+j+struct.pack('<I4s',len(blob),b'BIN\x00')+blob)
if __name__=='__main__':
 assert not (D/'C1-low.glb').exists()
 theta,steps=solve();p=low(theta);v,q=cc(p,Q);assert np.array_equal(q,FQ);assert calls<=50
 # The exact actual new binary Float32 position arrays are compared below.
 p32=p.astype('float32');v32=v.astype('float32');oldp=old['lowP'];oldv=old['evalP'];outside=np.all(M[:,allowed]==0,axis=1)
 assert np.array_equal(p32[~allowed],oldp[~allowed]) and np.array_equal(v32[outside],oldv[outside])
 glb_write(D/'C1-low.glb',p,Q,'C1_original_low_quad_same_topology');glb_write(D/'C1-cc1.glb',v,FQ,'C1_evaluated_same_topology')
 np.savez_compressed(D/'C1-mesh.npz',lowP=p32,lowQ=Q,evalP=v32,evalQ=FQ)
 (D/'C1-low-cage.json').write_text(json.dumps({**cage,'positionsH':p.tolist()},indent=2)+'\n')
 actual0=measure(oldv.astype(float));actual1=measure(v32.astype(float))
 result={'protocolSHA256':sha(D/'protocol.md'),'controlsSHA256':sha(D/'controls.json'),'sourceObservationsSHA256':sha(D/'local-observations.json'),'C0LowSHA256':sha(PARENT/'native-low.glb'),'C0CC1SHA256':sha(PARENT/'native-cc1.glb'),'C1LowSHA256':sha(D/'C1-low.glb'),'C1CC1SHA256':sha(D/'C1-cc1.glb'),'actualResidualCalls':calls,'parameters':dict(zip(C['parameterNames'],theta.tolist())),'evaluationLedger':ledger,'steps':steps,'lowAllowedIDs':np.flatnonzero(allowed).tolist(),'lowActualMovedRows':int(np.count_nonzero(np.any(p32!=oldp,axis=1))),'lowMaxDeltaH':float(np.max(np.linalg.norm(p32-oldp,axis=1))),'allOutsideLowExactlyEqual':True,'evalExactlyProtectedRows':int(outside.sum()),'evalOutsideSupportExact':True,'evalActualMovedRows':int(np.count_nonzero(np.any(v32!=oldv,axis=1))),'CCLinearBaselineMaxDeltaH':float(np.max(abs(M@P0-V0))),'C0MeasuredActual':actual0,'C1MeasuredActual':actual1,'scope':'Single fixed source-only six-handle solve, no other exported variants; local arcs true actual Float32 section projections, not image-ground-truth correspondence.'}
 (D/'fit-receipt.json').write_text(json.dumps(result,indent=2)+'\n')
 print('actual calls',calls,'theta',result['parameters'],'moving',result['lowActualMovedRows'],result['lowMaxDeltaH'],'exact eval protected',result['evalExactlyProtectedRows'])
 for k in ['C0MeasuredActual','C1MeasuredActual']:
  r=result[k];print(k,'jaw',r['jaw'],'arcs',[(a['frame'],a['region'],a['symmetricArcDistancePx'])for a in r['profileArcs']],'throat',r['fixedOriginalThroatP95Degrees'],r['fixedOriginalThroatAbove40'])
 print(result['C1LowSHA256'],result['C1CC1SHA256'])
