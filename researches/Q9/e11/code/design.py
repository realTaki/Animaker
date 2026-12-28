"""Independently authored shared body profiles and connected/disjoint junction construction.
Only calibrated silhouette masks and semantic rest rig landmarks enter this code.
"""
from pathlib import Path
from collections import defaultdict,Counter
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import binary_dilation
from common import C,sha,dump,unit,project,norms,point_to_segment

def frame_from_dir(t):
 t=unit(t);front=np.array([0.,0.,1.]);f=front-t*(t@front)
 if np.linalg.norm(f)<1e-8:f=np.array([0.,1.,0.])-t*(t@np.array([0.,1.,0.]))
 f=unit(f);s=np.cross(t,f);return f,s,t
def control_centers(A):
 # Original station positions at fixed anatomical fractions along known semantic bones.
 hip=A['hips'];legs=[A['leftUpperLeg'],A['rightUpperLeg']];top=A['head']+.25*(A['head']-A['neck'])
 y0=hip[1]-.35*(hip[1]-np.mean([x[1]for x in legs]));base=hip.copy();base[1]=y0
 spine=np.stack([base,A['spine'],A['chest'],A['upperChest'],A['neck'],A['head'],top]);y=spine[:,1]
 assert np.all(np.diff(y)>0)
 f=PchipInterpolator(y,spine,axis=0);ty=y0+(top[1]-y0)*np.array(C['torso_control_t']);out={'torso':f(ty)}
 for side,S in [('L','left'),('R','right')]:
  for reg,names,key in [('arm',('UpperArm','LowerArm','Hand'),'arm_controls'),('leg',('UpperLeg','LowerLeg','Foot'),'leg_controls')]:
   q=[A[S+k]for k in names];out[reg+'.'+side]=np.array([q[int(j)]*(1-t)+q[int(j)+1]*t for j,t in C[key]])
 return out
def path_dir(P):
 # Centered secant at interior controls, first/last one-sided.
 return unit(np.vstack([P[1]-P[0],P[2:]-P[:-2],P[-1]-P[-2]]))

def read_train(path):
 import json
 rec=json.loads((path/'manifest.json').read_text());assert rec['source_sha256']==C['source_sha256'] and rec['train_views']==C['train_views'] and rec['resolution']==C['train_size']
 for n,h in rec['files'].items():assert sha(path/n)==h
 rig=json.loads((path/'rig.json').read_text());A={k:np.array(v,float)for k,v in rig['anchors'].items()}
 masks=[]
 for i,v in enumerate(C['train_views']):
  m=np.load(path/f'mask-{i}.npy',allow_pickle=False);assert m.shape==(C['train_size'],)*2 and m.dtype==bool
  masks.append(binary_dilation(m,iterations=1))
 return rig,A,masks

def ray_profiles(A,masks):
 ctr=control_centers(A);directions=np.linspace(0,2*np.pi,8,endpoint=False);rad=np.arange(C['radial_max_mm']+1,dtype=float)
 out={};diagnostic={}
 for region,P in ctr.items():
  Dt=path_dir(P);data=[];valid=[]
  for p,t in zip(P,Dt):
   f,s,_=frame_from_dir(t);row=[];flags=[]
   for a in directions:
    q=p+rad[:,None]*(np.cos(a)*f+np.sin(a)*s)
    occupied=np.ones(len(q),bool)
    for vw,mask in zip(C['train_views'],masks):
     pr=project(q,vw,C['train_size']);xy=np.floor(pr[:,:2]).astype(int);good=(xy>=0).all(1)&(xy<C['train_size']).all(1);z=np.zeros(len(q),bool);z[good]=mask[xy[good,1],xy[good,0]];occupied&=z
    j=np.flatnonzero(~occupied)
    ok=bool(occupied[0] and len(j) and j[0]>=2)
    row.append(float(j[0]-1)if ok else np.nan);flags.append(ok)
   data.append(row);valid.append(flags)
  data=np.array(data);valid=np.array(valid);bad=int((~valid).sum())
  diagnostic[region]={'supports':valid.tolist(),'missing':bad,'rays':int(valid.size),'minimum_station_support':int(valid.sum(1).min())}
  # Every control station must have adequate angular evidence; missing at most 10% overall.
  if bad/valid.size>C['ray_max_failure_fraction'] or np.any(valid.sum(1)<C['port_min_support']):
   continue
  # Prespecified periodic interpolation between actual observed angular neighbors only.
  for j,row in enumerate(data):
   k=np.flatnonzero(valid[j]);data[j]=np.interp(np.arange(8),np.r_[k[-1]-8,k,k[0]+8],np.r_[row[k[-1]],row[k],row[k[0]]])
  out[region]=(P,Dt,data)
 return out,diagnostic

def sections(P,Dt,R,nrings,nrad):
 # Anatomically shared interpolated controls; PCHIP nonnegative support radii.
 t=np.r_[0,np.cumsum(np.linalg.norm(np.diff(P,axis=0),axis=1))];t/=t[-1];u=np.linspace(0,1,nrings);v=PchipInterpolator(t,P,axis=0);cen=v(u);tan=unit(v.derivative()(u))
 radii=PchipInterpolator(t,R,axis=0)(u)
 rings=[]
 for p,d,rad in zip(cen,tan,radii):
  f,s,_=frame_from_dir(d);a=np.arange(nrad)*2*np.pi/nrad
  # Positive periodic harmonic angular profile through eight measured supports.
  rr=np.interp(np.arange(nrad)*8/nrad,np.arange(9),np.r_[rad,rad[0]])
  rings.append(p+rr[:,None]*(np.cos(a)[:,None]*f+np.sin(a)[:,None]*s))
 return np.stack(rings),cen,tan

def strip(a,b):
 return [[int(a[j]),int(a[(j+1)%len(a)]),int(b[j])] for j in range(len(a))]+[[int(a[(j+1)%len(a)]),int(b[(j+1)%len(a)]),int(b[j])] for j in range(len(a))]
def add_points(P,V):i=len(P);P.extend(np.asarray(V,float).reshape(-1,3).tolist());return np.arange(i,len(P))
def faces_for_grid(ids,skip=None):
 F=[];flags=[]
 for i,(a,b) in enumerate(zip(ids[:-1],ids[1:])):
  for j in range(len(a)):
   q=(j+1)%len(a);isport=bool(skip and (i,j) in skip)
   F.extend([[int(a[j]),int(a[q]),int(b[j])],[int(a[q]),int(b[q]),int(b[j])]])
   flags.extend([isport,isport])
 return F,flags
def cap(P,F,R):
 mid=int(add_points(P,np.array(P)[R].mean(0))[0])
 for i in range(len(R)):F.append([mid,int(R[(i+1)%len(R)]),int(R[i])])
def boundary_port(F,ids):
 # Verify true directed hole border. Connector starts with opposite directed edge orientation.
 D=defaultdict(list)
 for t in F:
  for i,j in zip(t,np.roll(t,-1)):D[tuple(sorted((i,j)))].append((i,j))
 E=[x[0]for k,x in D.items()if len(x)==1 and k[0]in ids and k[1]in ids]
 assert len(E)==len(ids) and set(i for i,j in E)==ids
 nxt=dict(E);start=min(ids);loop=[start]
 while nxt[loop[-1]]!=start:
  a=nxt[loop[-1]];assert a not in loop;loop.append(a)
 assert len(loop)==len(ids)
 return np.array(loop[::-1],int)
def align(P,port,R):
 V=np.array(P,float);r=np.asarray(R);best=min(range(len(port)),key=lambda k:float(np.square(V[np.roll(port,k)]-V[r]).sum()));return np.roll(port,best)
def collar(P,F,port,R,nextR,hostNormals=None):
 # One spatial Hermite midpoint collar; preserves both exact boundaries and their topology.
 port=align(P,np.asarray(port),np.asarray(R));V=np.array(P,float);p=V[port];q=V[R];q2=V[nextR];d=q-p;L=np.linalg.norm(d,axis=1)
 d0=d.copy()
 if hostNormals is not None:
  hn=np.stack([hostNormals.get(int(i),np.zeros(3))for i in port]);proj=d-hn*np.sum(d*hn,axis=1)[:,None];good=np.linalg.norm(proj,axis=1)>1e-6
  d0[good]=unit(proj[good])*L[good,None]
 d1=unit(q2-q)*L[:,None];mid=.5*(p+q)+.125*(d0-d1)
 ids=add_points(P,mid);F.extend(strip(port,ids));F.extend(strip(ids,R))
def root_insert(P,F,R,cen,root,side):
 # Competent sealed loft overlap on A, two original proximal rings, same ring order.
 V=np.array(P,float)[R]-cen;near=cen*.55+root*.45
 p0=add_points(P,root+V*.72);p1=add_points(P,near+V*.92)
 F.extend(strip(p0,p1));F.extend(strip(p1,R));cap(P,F,p0)
def split_budget(P,F,protected,target):
 """Deterministic longest interior edge splitting only inside two junction patch faces.
 A geometric midpoint, two shared incident triangles become four. No degenerate faces/dummy geometry.
 """
 if len(F)>target or (target-len(F))%2:return False
 while len(F)<target:
  edge=defaultdict(list)
  for i,t in enumerate(F):
   for u,v in zip(t,np.roll(t,-1)):edge[tuple(sorted((u,v)))].append(i)
  candidates=[(k,ij)for k,ij in edge.items()if len(ij)==2 and not any(protected[x]for x in ij)]
  if not candidates:return False
  V=np.array(P,float);(u,v),rows=max(candidates,key=lambda q:(float(np.linalg.norm(V[q[0][0]]-V[q[0][1]])),tuple(-x for x in q[0])))
  if np.linalg.norm(V[u]-V[v])<1e-9:return False
  idx=int(add_points(P,(V[u]+V[v])/2)[0]);new=[]
  for i in rows:
   t=F[i];k=next(j for j in range(3)if set((t[j],t[(j+1)%3]))=={u,v});a,b,c=t[k],t[(k+1)%3],t[(k+2)%3];F[i]=[a,idx,c];new.append([idx,b,c])
  F.extend(new);protected.extend([False]*len(new))
 return len(F)==target
def topology(P,F):
 F=np.asarray(F,int);q=np.asarray(P,float)[F];na=np.linalg.norm(np.cross(q[:,1]-q[:,0],q[:,2]-q[:,0]),axis=1);le=np.linalg.norm(q-np.roll(q,1,axis=1),axis=2).max(1);deg=int(np.sum(na<=1e-7*le**2))
 E=defaultdict(list)
 for t in F:
  for a,b in zip(t,np.roll(t,-1)):E[tuple(sorted((a,b)))].append(a<b)
 par=list(range(len(P)))
 def root(i):
  while par[i]!=i:par[i]=par[par[i]];i=par[i]
  return i
 def merge(a,b):
  par[root(a)]=root(b)
 bd=defaultdict(list)
 for (a,b),k in E.items():
  merge(a,b)
  if len(k)==1:bd[a].append(b);bd[b].append(a)
 cycles=[];seen=set()
 for x in bd:
  if x in seen:continue
  todo=[x];seen.add(x);n=0
  while todo:
   y=todo.pop();n+=1
   for z in bd[y]:
    if z not in seen:seen.add(z);todo.append(z)
  cycles.append(n)
 return dict(vertices=len(P),triangles=len(F),edges=len(E),euler=len(P)-len(E)+len(F),components=len({root(k)for k in np.unique(F)}),unused=len(P)-len(np.unique(F)),zeroArea=deg,boundaryEdges=len([k for k,e in E.items()if len(e)==1]),boundaryCycles=sorted(cycles),boundaryRegular=all(len(k)==2 for k in bd.values()),nonManifold=sum(len(k)>2 for k in E.values()),wrongOrientation=sum(len(k)==2 and k[0]==k[1]for k in E.values()))

def build(A,prof):
 # Shared original loft ring geometry, all protected common faces use same indices in both arms.
 P=[];ids={};centers={};radiilist={}
 for reg,(p,t,R) in prof.items():
  n=C['torso_rings']if reg=='torso'else C['arm_rings']if reg.startswith('arm')else C['leg_rings'];m=C['torso_radial']if reg=='torso'else C['limb_radial']
  v,cen,tan=sections(p,t,R,n,m);ids[reg]=add_points(P,v).reshape(n,m);centers[reg]=cen;radiilist[reg]=float(np.median(R))
 V0=np.array(P,float);tr=ids['torso'];S=[]
 for side,sector in [('L',8),('R',24)]:
  # Canonical left after Y180 is +X.
  y=A['leftUpperArm'if side=='L'else 'rightUpperArm'][1];k=int(np.argmin(abs(centers['torso'][:,1]-y)));lo=k-2;hi=k+2;assert 0<=lo<hi<len(tr)-1
  l=sector-4;h=sector+4;cells={(i,j)for i in range(lo,hi)for j in range(l,h)}
  port=set(tr[lo,j]for j in range(l,h+1))|set(tr[hi,j]for j in range(l,h+1))|set(tr[i,l]for i in range(lo,hi+1))|set(tr[i,h]for i in range(lo,hi+1));assert len(port)==24
  S.append((side,cells,port))
 cells=set().union(*[s[1]for s in S])
 FT,mark=faces_for_grid(tr,cells);protectedTr=[f for f,m in zip(FT,mark)if not m];portTr=[f for f,m in zip(FT,mark)if m]
 Fbase=protectedTr.copy()
 for reg in ids:
  if reg=='torso':continue
  f,_=faces_for_grid(ids[reg]);Fbase.extend(f)
 expected=[tr[-1].tolist()]+[ids[k][-1].tolist()for k in ['arm.L','arm.R','leg.L','leg.R']]
 out={}
 # Anchors used only to construct original proximal overlap in A; no source geometry.
 PA=P.copy();FA=Fbase.copy()+portTr.copy();protA=[True]*len(Fbase)+[False]*len(portTr)
 cap(PA,FA,tr[0])
 for side,key in [('L','left'),('R','right')]:
  for reg,a,b in [('arm','UpperArm','LowerArm'),('leg','UpperLeg','LowerLeg')]:
   k=reg+'.'+side;v=centers[k][0];u=A[key+a];w=A[key+b];axis=unit(w-u)
   root=u-.06*np.linalg.norm(w-u)*axis if reg=='arm' else u+axis*((centers['torso'][0,1]+20-u[1])/axis[1])
   root_insert(PA,FA,ids[k][0],v,root,side)
 protA += [False]*(len(FA)-len(protA));out['A']=(PA,FA,protA)
 PB=P.copy();FB=Fbase.copy();protB=[True]*len(Fbase)
 # Build actual shoulder hole collars using physical adjacent trunk normals before joining.
 hostP=V0;tri=np.asarray(protectedTr,int);nn=np.zeros_like(hostP);q=hostP[tri];cr=np.cross(q[:,1]-q[:,0],q[:,2]-q[:,0])
 for j in range(3):np.add.at(nn,tri[:,j],cr)
 hn={i:v for i,v in enumerate(unit(nn))}
 for side,_,port in S:
  r=boundary_port(protectedTr,port);k='arm.'+side;collar(PB,FB,r,ids[k][0],ids[k][1],hn)
 # Shared curved sagittal crotch rail and two branch loops with opposite rail orientation.
 r=tr[0];q0=V0[r[0]];q1=V0[r[16]];u=np.linspace(0,1,9)[1:-1];rail=q0*(1-u[:,None])+q1*u[:,None]
 gap=centers['torso'][0,1]-.5*(centers['leg.L'][0,1]+centers['leg.R'][0,1]);assert gap>0
 rail[:,1]-=.75*gap*np.sin(np.pi*u);rail_ids=add_points(PB,rail)
 left=np.r_[r[16::-1],rail_ids];right=np.r_[r[0],r[:15:-1],rail_ids[::-1]];assert len(left)==len(right)==24
 collar(PB,FB,left,ids['leg.L'][0],ids['leg.L'][1]);collar(PB,FB,right,ids['leg.R'][0],ids['leg.R'][1])
 protB += [False]*(len(FB)-len(protB));out['B']=(PB,FB,protB)
 result={}
 protected_xyz=V0[np.array(Fbase,int)]
 external=[V0[np.array(q,int)].copy() for q in expected]
 for k,(p,f,pr) in out.items():
  # A full trunk has interior shoulder grid vertices that become unused when B cuts real ports.
  # Remove unused storage rows; never preserve a dummy vertex to fake a shared index prefix.
  ff=np.array(f,int);used=np.unique(ff);remap=np.full(len(p),-1);remap[used]=np.arange(len(used))
  p=np.array(p,float)[used].tolist();f=remap[ff].tolist()
  before=topology(p,f);shape={**before,'pre_budget_triangles':len(f)}
  # Verify structural topological requirements before spending fitting/evaluation effort.
  assert before['nonManifold']==before['wrongOrientation']==before['zeroArea']==before['unused']==0 and before['boundaryRegular']
  assert before['boundaryCycles']==[24,24,24,24,32]
  assert before['components']==(5 if k=='A'else 1) and before['euler']==(5 if k=='A'else -3)
  if not split_budget(p,f,pr,C['target_triangles']):raise ValueError(f'{k}: exact matched triangle budget infeasible {len(f)}')
  p=np.array(p,float);f=np.array(f,np.int32);pr=np.array(pr,bool)
  after=topology(p,f);assert after['triangles']==C['target_triangles'] and after['boundaryCycles']==before['boundaryCycles'] and after['components']==before['components'] and after['euler']==before['euler'] and after['zeroArea']==after['wrongOrientation']==after['nonManifold']==0
  assert np.array_equal(p[f[pr]],protected_xyz)
  result[k]=(p,f,pr,shape,after)
 # Same shared protected directed face coordinates exact despite compacted unused port rows.
 assert np.array_equal(result['A'][0][result['A'][1][result['A'][2]]],result['B'][0][result['B'][1][result['B'][2]]])
 return result,external,radiilist,len(np.unique(np.array(Fbase,int))),ids,centers

def shared_weight_parameters(A,profile):
 # Common observed cross-section radius per anatomical bone segment; nearest spatial kernel.
 names=C['candidate_rig_names'];child={'hips':'spine','spine':'chest','chest':'upperChest','upperChest':'neck','neck':'head'}
 for side in ['left','right']:
  for j,k in [('Shoulder','UpperArm'),('UpperArm','LowerArm'),('LowerArm','Hand'),('Hand','MiddleProximal'),('UpperLeg','LowerLeg'),('LowerLeg','Foot'),('Foot','Toes')]:child[side+j]=side+k
 seg=[];sigma=[]
 for n in names:
  a=A[n];b=A[child[n]]if n in child else A['head']+(A['head']-A['neck'])
  reg='torso'
  if n.startswith(('left','right')):
   side='L'if n.startswith('left')else 'R';reg=('leg'if n.endswith(('UpperLeg','LowerLeg','Foot'))else 'arm')+'.'+side
  pe,dt,r=profile[reg]
  x=point_to_segment(pe,a,b);# nearest low controls to segment; deterministic median observed local radii.
  # Pick controls inside segment projection and within shortest half for that branch.
  ix=np.argsort(x,kind='stable')[:max(1,len(x)//2)]
  s=max(C['weight_min_radius_mm'],float(np.median(r[ix])))
  seg.append([a.tolist(),b.tolist()]);sigma.append(s)
 return {'names':names,'segments':seg,'radius_mm':sigma,'weight_rule':'Same analytic strongest four Gaussian scores on common observed radii, fixed skeleton segment distance.'}
def apply_weights(P,w):
 d=np.stack([point_to_segment(P,np.array(a),np.array(b))/s for (a,b),s in zip(w['segments'],w['radius_mm'])],axis=1)
 score=np.exp(-d*d/C['weight_kernel_denominator'])
 order=np.array(sorted(range(len(w['names'])),key=lambda k:w['names'][k]))
 k=order[np.argsort(-score[:,order],axis=1,kind='stable')[:,:4]];v=np.take_along_axis(score,k,axis=1)
 for i in np.flatnonzero(v.sum(1)==0):v[i]=[1,0,0,0]
 v=v/v.sum(1,keepdims=True);return k.astype(np.uint16),v.astype(np.float32)
