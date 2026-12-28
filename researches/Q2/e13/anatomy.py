"""Original real Manju modular geometry, shared physical rims and native morph
positions. Source inputs are the already accepted scoped R3 actual carrier."""
from pathlib import Path
import collections,hashlib,json,os,sys
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import spsolve
from glb_io import GLB
D=Path(__file__).parent
ROOT=Path(os.environ.get('E13_REPO','/home/ubuntu/animaker-migration62/consolidated-role-worktree'))
sys.path.insert(0,str(ROOT/'tasks/willow/studies/semantic-face-patch'))
from planar_surface_cut import area,cross,key,clip,ccwpoly,arrangement,triangulate
SOURCE=Path(os.environ.get('E13_R3','/workspace/animaker-manju-model62/dist/manju-study/native-face-template/complete-head/rear3'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,x):Path(p).write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def unit(x):return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-20)
def smooth(a,b,x):
 t=np.clip((x-a)/(b-a),0,1);return t*t*(3-2*t)
def boundary(f):
 E=collections.defaultdict(list)
 for t in f:
  for a,b in zip(t,np.roll(t,-1)):E[tuple(sorted((int(a),int(b))))].append((int(a),int(b)))
 bad=[k for k,v in E.items()if len(v)>2 or len(v)==2 and v[0]!=v[1][::-1]]
 edge={a:b for z in E.values()if len(z)==1 for a,b in z};assert len(edge)==sum(len(z)==1 for z in E.values())
 loops=[]
 while edge:
  first=next(iter(edge));u=first;row=[]
  for _ in range(len(E)+1):
   row.append(u);u=edge.pop(u)
   if u==first:break
   assert u in edge
  assert u==first
  loops.append(np.array(row,int))
 return bad,loops
def normals(p,f):
 t=p[f];a=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]);n=np.zeros_like(p)
 for j in range(3):np.add.at(n,f[:,j],a)
 return unit(n)
def vol(p,f):return float(np.einsum('ij,ij->i',p[f[:,0]],np.cross(p[f[:,1]],p[f[:,2]])).sum()/6)
def chart(P,F):
 tr=P[F];a=tr[:,0,:2];u=tr[:,1,:2]-a;v=tr[:,2,:2]-a;det=u[:,0]*v[:,1]-u[:,1]*v[:,0];ok=np.abs(det)>1e-15
 def eval(xy):
  p=np.asarray(xy,float);z=p[None,:,:]-a[:,None,:];b=np.divide(z[:,:,0]*v[:,None,1]-z[:,:,1]*v[:,None,0],det[:,None],out=np.zeros(z.shape[:2]),where=ok[:,None]);c=np.divide(u[:,None,0]*z[:,:,1]-u[:,None,1]*z[:,:,0],det[:,None],out=np.zeros(z.shape[:2]),where=ok[:,None]);hit=ok[:,None]&(b>=-2e-7)&(c>=-2e-7)&(b+c<=1+2e-7)
  Z=tr[:,0,2,None]+b*(tr[:,1,2]-tr[:,0,2])[:,None]+c*(tr[:,2,2]-tr[:,0,2])[:,None];out=np.max(np.where(hit,Z,-np.inf),axis=0)
  if not np.isfinite(out).all():raise ValueError('outside actual original front chart')
  return out
 return eval
def ring_bridge(a,b,front=True):
 # for front=True, orientation at first ring a follows its supplied
 # boundary direction; for back cap of globe it must reverse.
 f=[]
 for i in range(len(a)):
  j=(i+1)%len(a);f.extend([[a[i],a[j],b[j]],[a[i],b[j],b[i]]])
 return np.array(f if front else [x[::-1]for x in f],int)
def ellipsoid(center,radius,n=10,rings=4):
 # Closed true low patch with two unique poles and smooth ring positions.
 P=[];Y=[]
 for k in range(1,rings+1):
  t=np.pi*k/(rings+1)
  for i in range(n):
   a=2*np.pi*i/n;P.append([np.sin(t)*np.cos(a),np.cos(t),np.sin(t)*np.sin(a)])
 top=len(P);P.append([0,1,0]);bottom=len(P);P.append([0,-1,0]);P=np.asarray(P)*radius+center
 F=[]
 for k in range(rings-1):F.extend(ring_bridge(np.arange(k*n,(k+1)*n),np.arange((k+1)*n,(k+2)*n)).tolist())
 for i in range(n):
  j=(i+1)%n;F.extend([[top,i,j],[bottom,(rings-1)*n+j,(rings-1)*n+i]])
 F=np.asarray(F,int)
 if vol(P,F)<0:F=F[:,::-1]
 return P,F
def toothrow(cx,cy,z0,q,lower):
 P=[];F=[]
 # Six compact, individual rounded teeth, no overlapping boxes.
 for i,x in enumerate(np.linspace(-.018,.018,6)):
  radius=np.array([.00315,.0045,.0034]);y=cy+(.0072 if not lower else -.0085-.010*q);z=z0-.036-.006*(abs(x)/.02)**2
  v,f=ellipsoid([cx+x*(1+.18*q),y,z],radius,8,3);F.extend((f+len(P)).tolist());P.extend(v.tolist())
 return np.asarray(P),np.asarray(F,int)
def tongue(cx,cy,z0,q):
 return ellipsoid([cx,cy-.016-.006*q,z0-.061],[.0175,.0055,.011],12,5)
def oral_modules(rimP,q,theta=None):
 # True matched station cavity wall. First actual rim is not duplicated
 # in assembled geometry; all depths recede from same physical source seat.
 p=np.asarray(rimP);cx=(p[:,0].min()+p[:,0].max())/2;cy=(p[:,1].min()+p[:,1].max())/2;z0=float(np.median(p[:,2]))
 if theta is None:
  theta=np.arctan2((p[:,1]-cy)/max(np.ptp(p[:,1])/2,1e-7),(p[:,0]-cx)/max(np.ptp(p[:,0])/2,1e-7))
 a=np.cos(theta);b=np.sin(theta)
 # Inner vestibule grows behind the visible lip. Deep chamber remains
 # a compact concave cavity with enough true geometry for dental/tongue.
 cY=cy+.007*q-.005-.004*q
 r1=p.copy();r1[:,2]-=.010
 r2=np.c_[cx+.034*a,cY+(.029+.005*q)*b,z0-.041+.002*a*a]
 r3=np.c_[cx+.024*a,cY+.022*b,z0-.073+.001*a*a]
 pole=np.array([[cx,cY,z0-.083]])
 # Teeth upper fixed relative to anatomical mouth center. Keep tongue/
 # lower row linked to motion, not to the camera or texture.
 fixedcy=cy+.007*q # counteract shift of true rim center on opening.
 up,uf=toothrow(cx,fixedcy,z0,q,False);lo,lf=toothrow(cx,fixedcy,z0,q,True);tu,tf=tongue(cx,fixedcy,z0,q)
 return [r1,r2,r3,pole],[(up,uf),(lo,lf),(tu,tf)],theta
def build():
 g=GLB(SOURCE/'native-complete-head.glb');assert sha(SOURCE/'native-complete-head.glb')=='8b5215bf51d5339b953f0c3cfb18967c289df828c81cb9e21ef8aa1dae9835fe'
 z=np.load(SOURCE/'complete.npz');P0=z['P'].astype('float32').astype(float);F0=[z[k].astype(int)for k in ('S','C','E0','E1','R','K','A','B')]
 for j,f in enumerate(F0):
  ids=np.unique(f);assert np.array_equal(g.arr(g.prim(j)['attributes']['POSITION']),P0[ids]) and np.array_equal(g.arr(g.prim(j)['attributes']['POSITION'])[g.faces(j)],P0[f])
 p=list(P0);parts=[];frontchart=chart(P0,np.vstack(F0[:4]));# real existing full front projected chart
 def add(array):
  i=len(p);p.extend(np.asarray(array).tolist());return np.arange(i,len(p),dtype=int)
 # Cut tiny source-backed mouth lens exactly through S front chart.
 x0=.019;yc=.115;hh=.0025;ox=.045;oy=.037;ang=np.linspace(0,2*np.pi,32,endpoint=False);x=ox*np.cos(ang);y=yc+oy*np.sin(ang);poly=ccwpoly(np.c_[x,y]*264.)
 ret=[];hole=[];newmap={};changed=[]
 def get(q,t,T):
  for i,v in enumerate(T):
   if np.linalg.norm(q-v)<1e-7:return int(t[i])
  a,b,c=T;x=np.linalg.solve(np.stack([b-a,c-a],1),q-a);xyz=np.r_[q/264.,P0[t[0],2]+x[0]*(P0[t[1],2]-P0[t[0],2])+x[1]*(P0[t[2],2]-P0[t[0],2])];k=key(q)
  if k in newmap:
   j=newmap[k];assert np.linalg.norm(np.asarray(p[j])-xyz)<1e-7;return j
  j=len(p);p.append(xyz.tolist());newmap[k]=j;return j
 for j,t in enumerate(F0[0]):
  T=P0[t,:2]*264
  if np.any(T.max(0)<poly.min(0)) or np.any(T.min(0)>poly.max(0)):ret.append(t.tolist());continue
  H=clip(T,poly)
  if len(H)<3 or area(H)<1e-7:ret.append(t.tolist());continue
  changed.append(j);kee=[q for q0 in arrangement(T,H)for q in triangulate(q0)];cut=triangulate(H)
  assert abs(sum(area(q)for q in kee+cut)-area(T))<1e-5
  ret.extend([[get(q,t,T)for q in f]for f in kee]);hole.extend([[get(q,t,T)for q in f]for f in cut])
 S=np.array(ret,int);hf=np.asarray(hole,int);bad,lo=boundary(hf);assert not bad and len(lo)==1;mouthOuter=lo[0]
 O=np.asarray(p)[mouthOuter,:2];mtheta=np.arctan2((O[:,1]-yc)/oy,O[:,0]/ox);mouthRows=[mouthOuter];mouthRegion=[]
 def inner_mouth(q):
  x=x0*np.cos(mtheta)*(1+.35*q);u=np.sin(mtheta)
  y=yc+hh*u+.001*np.exp(-(x/.013)**2)+q*(.002*np.maximum(0,u)-.014*np.maximum(0,-u))
  return np.c_[x,y]
 for j in range(1,5):
  xy=(1-j/4)*O+j/4*inner_mouth(0);rr=add(np.c_[xy,frontchart(xy)])
  mouthRegion.extend(ring_bridge(mouthRows[-1],rr,True).tolist());mouthRows.append(rr)
 mouth=mouthRows[-1];mouthRegion=np.asarray(mouthRegion,int)
 print('mouth support cut faces',len(changed),'actual outer/inner rim',len(mouthOuter),len(mouth),'support polygon area px2',area(poly),flush=True)
 C=F0[1];eyeRims=[];eyeWalls=[];globes=[];eyeData=[]
 for ei,E in enumerate(F0[2:4]):
  bad,L=boundary(E);assert not bad and len(L)==1;ring=L[0];eyeRims.append(ring);old=P0[ring];center=old[:,:2].mean(0)
  # Actual skin membranes (six station rows), fixed original external
  # aperture and shared canthi. No deformation of old orbital triangulation.
  echart=chart(P0,E);xx=old[:,0];left=int(np.argmin(xx));right=int(np.argmax(xx));line=old[left,1]+(old[right,1]-old[left,1])*(xx-old[left,0])/(old[right,0]-old[left,0])
  canthi={left,right};L=[ring.copy()];wall=[]
  def lidxy(q,t):
   xy=old[:,:2].copy();xy[:,1]+=(line-xy[:,1])*q*t
   return xy
  for k in range(1,7):
   xy=lidxy(.035,k/6);v=np.c_[xy,echart(xy)];rr=ring.copy()
   use=np.array([i for i in range(len(ring)) if i not in canthi]);rr[use]=add(v[use]);L.append(rr)
   w=ring_bridge(L[-2],L[-1]);wall.extend([f for f in w if len(set(f))==3])
  wall=np.asarray(wall,int);inner=L[-1];eyeWalls.append((wall,inner))
  ix=np.unique(E);mp={a:j for a,j in zip(ix,add(P0[ix]-[0,0,.006]))};front=np.vectorize(mp.__getitem__)(E);rf=np.asarray([mp[x]for x in ring],int);rows=[rf];back=[]
  center=np.mean(P0[ring,:2],0)
  # Back hemisphere-like three matched contour rings; front optic is
  # precisely original source pigment chart, separate from actual lid.
  for s,d in [(0.94,.025),(.65,.065),(.25,.090)]:
   xy=center+s*(old[:,:2]-center);z0=echart(xy)-.006-d;rows.append(add(np.c_[xy,z0]))
   back.extend(ring_bridge(rows[-2],rows[-1],False).tolist())
  pole=int(add([[*center,echart(center[None])[0]-.106]])[0]);last=rows[-1]
  for j in range(len(last)):back.append([last[j],pole,last[(j+1)%len(last)]])
  back=np.array(back,int)
  assert not boundary(np.vstack([front,back]))[0] and not boundary(np.vstack([front,back]))[1]
  if vol(np.asarray(p),np.vstack([front,back]))<=0:raise ValueError('nonpositive independent globe')
  globes.append((front,back));eyeData.append({'oldRing':ring,'wallInner':inner,'frontMap':mp,'center':center,'lidRows':L,'line':line,'use':use,'opticFace':E})
 # Mouth physical wall shared exact rim. Cavity surfaces are behind
 # actual outer skin and distinct from simple opaque face disk.
 arrays,dent,theta=oral_modules(np.asarray(p)[mouth],0)
 inn=[add(v)for v in arrays];mf1=ring_bridge(mouth,inn[0],True);mf2=np.vstack([ring_bridge(inn[0],inn[1],True),ring_bridge(inn[1],inn[2],True),[[inn[2][i],inn[2][(i+1)%len(inn[2])],inn[3][0]]for i in range(len(inn[2]))]])
 tooth=[]
 for v,f in dent:
  ids=add(v);tooth.append((ids,ids[f]))
 # Keep all native ears/rear/neck exactly; separate geometry parts.
 parts=[('face_main',S,'skin',0),('orbital_skin',C,'skin',1),('rear_cranium',F0[4],'rear',4),('neck',F0[5],'rear',5),('ear_R',F0[6],'ear',6),('ear_L',F0[7],'ear',7)]
 for ei,((F1,F2),(wall,_)) in enumerate(zip(globes,eyeWalls)):
  s='R' if ei==0 else 'L';parts.extend([(f'lid_wall_{s}',wall,'skin',-1),(f'globe_{s}_front',F1,'optic',-1),(f'globe_{s}_back',F2,'sclera',-1)])
 parts.extend([('mouth_surface',mouthRegion,'skin',-1),('mouth_lip_wall',mf1,'lip',-1),('recessed_oral_cavity',mf2,'cavity',-1),('upper_teeth',tooth[0][1],'teeth',-1),('lower_teeth',tooth[1][1],'teeth',-1),('tongue',tooth[2][1],'tongue',-1)])
 P=np.asarray(p).astype('float32').astype(float)
 # True skin/cavity adjacency (exclude independent eyeball/teeth/tongue)
 carrier=np.vstack([f for n,f,k,j in parts if k in ['skin','rear','ear','lip','cavity']])
 bad,loops=boundary(carrier);assert not bad
 print('skin/cavity actual boundary loops',[len(x)for x in loops],flush=True)
 assert sorted(map(len,loops))==sorted([len(eyeRims[0]),len(eyeRims[1]),78])
 # Actual static surrounding eye-collar; only independent membrane
 # topological ring moves. Original front lens is unchanged in XY.
 core=np.unique(C);common=np.intersect1d(core,np.unique(S));assert len(common)==54
 def blink(q):
  A=P.copy()
  for e0 in eyeData:
   ring=e0['oldRing'];old=P0[ring];line=e0['line'];use=e0['use'];echart=chart(P0,e0['opticFace'])
   for k,row in enumerate(e0['lidRows'][1:],1):
    xy=old[:,:2].copy();xy[:,1]+=(line-xy[:,1])*q*k/6
    A[row[use]]=np.c_[xy[use],echart(xy[use])]
  return A
 def mouthpose(q):
  A=P.copy()
  for j,row in enumerate(mouthRows[1:],1):
   xy=(1-j/4)*O+j/4*inner_mouth(q);A[row]=np.c_[xy,frontchart(xy)-q*.004*np.maximum(0,-np.sin(mtheta))*j/4]
  arr,dent,_=oral_modules(A[mouth],q,theta)
  for ii,ar in zip(inn,arr):A[ii]=ar
  for (ii,_),(vv,_) in zip(tooth,dent):A[ii]=vv
  return A
 M=[blink(.72),blink(.90),mouthpose(.5),mouthpose(1.)]
 # Exact authoring receipt: shared outer/ear/neck vertices unchanged and
 # local semantic edits. Geometry gates read back decoded real GLB later.
 occ={n:len(f) for n,f,k,j in parts};print('new module counts',occ,'total',sum(occ.values()),'morph moved rows',[int(np.count_nonzero(np.linalg.norm(a-P,axis=1)>1e-9)) for a in M],flush=True)
 np.savez_compressed(D/'B-anatomy.npz',P=P.astype('float32'),M=np.asarray(M).astype('float32'),mouth=mouth,eyeR=eyeWalls[0][1],eyeL=eyeWalls[1][1],carrier=carrier,mouthOuter=mouthOuter,mouthRows=np.array(mouthRows),lidRRows=np.array(eyeData[0]['lidRows']),lidLRows=np.array(eyeData[1]['lidRows']),**{n:f for n,f,k,j in parts})
 save(D/'B-parts.json',{'sourceSHA':sha(SOURCE/'native-complete-head.glb'),'sourceOriginalPCount':len(P0),'parts':[{'name':n,'material':k,'originalNode':j,'triangles':len(f)}for n,f,k,j in parts],'originalMouthCutFaces':changed,'mouthRimCount':len(mouth),'mouthSupportRimCount':len(mouthOuter),'actualEyeRimCounts':list(map(len,eyeRims)),'remainingPhysicalCarrierBoundaryLoops':list(map(len,loops)),'commonEyeRimCount':len(common),'totalTriangles':sum(occ.values()),'globePositiveVolumesH3':[vol(P,np.vstack(x))for x in globes],'fixedEarNeckRearMotion':all(np.array_equal(a[np.unique(np.vstack(F0[4:]))],P[np.unique(np.vstack(F0[4:]))])for a in M),'morphActualMovedRows':[int(np.count_nonzero(np.linalg.norm(a-P,axis=1)>1e-9))for a in M]})
if __name__=='__main__':build()
