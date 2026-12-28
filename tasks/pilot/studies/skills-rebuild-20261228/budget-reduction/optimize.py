#!/usr/bin/env python3
"""Original-role-only semantic endpoint simplification. No new P/UV/rig values."""
import sys,json,struct,hashlib,heapq,collections,time,math
from pathlib import Path
import numpy as np
SRC=Path(sys.argv[1]);OUT=Path(sys.argv[2]);raw=SRC.read_bytes();sha=hashlib.sha256(raw).hexdigest();assert sha=='c1e4d944c5a9e8969121a896afcc5c62928c7e484e9e11369da47f595428643f'
jl=struct.unpack_from('<I',raw,12)[0];g=json.loads(raw[20:20+jl]);bb=raw[28+jl:];old_access=g['accessors'];old_views=g['bufferViews']
def get(i):
 a=old_access[i];v=old_views[a['bufferView']];dt={5123:'<u2',5125:'<u4',5126:'<f4'}[a['componentType']];n={'SCALAR':1,'VEC2':2,'VEC3':3,'VEC4':4,'MAT4':16}[a['type']]
 return np.frombuffer(bb,dtype=dt,count=a['count']*n,offset=v.get('byteOffset',0)+a.get('byteOffset',0)).reshape(-1,n).copy()
def normals(P,F):
 q=P[F];n=np.cross(q[:,1]-q[:,0],q[:,2]-q[:,0]);a=np.linalg.norm(n,axis=1);return n/(a[:,None]+1e-30),a
def hair(P,F):
 n=(len(P)-2)//8;assert n*8+2==len(P);rings=P[:8*n].reshape(n,8,3)
 keep={0,1,n-2,n-1};maxerr=0.
 def add(a,b):
  nonlocal maxerr
  if b-a<2:return
  ii=np.arange(a+1,b);t=(ii-a)/(b-a);u=rings[a]+t[:,None,None]*(rings[b]-rings[a]);err=np.linalg.norm(rings[ii]-u,axis=2).max(1);k=int(np.argmax(err))
  if err[k]>.0018:
   r=int(ii[k]);keep.add(r);add(a,r);add(r,b)
  else:maxerr=max(maxerr,float(err[k]))
 ks=sorted(keep)
 for a,b in zip(ks,ks[1:]):add(a,b)
 ks=sorted(keep);q=np.r_[np.concatenate([np.arange(k*8,k*8+8)for k in ks]),n*8,n*8+1].astype(int);ff=[]
 for i in range(len(ks)-1):
  for j in range(8):
   a=i*8+j;b=i*8+(j+1)%8;c=(i+1)*8+j;d=(i+1)*8+(j+1)%8;ff.extend([[a,b,c],[b,d,c]])
 root=len(q)-2;tip=len(q)-1
 for j in range(8):
  k=(j+1)%8;ff.extend([[root,k,j],[(len(ks)-1)*8+j,(len(ks)-1)*8+k,tip]])
 ff=np.array(ff,int)
 # Match actual original orientation sign.
 def vol(A,B):return np.einsum('ij,ij->',A[B[:,0]],np.cross(A[B[:,1]],A[B[:,2]]))
 if vol(P[q],ff)*vol(P,F)<0:ff=ff[:,::-1]
 return q,ff,{'selectedRings':ks,'originalRings':n,'maxOmittedLinearError_m':maxerr,'rootTipExact':True}
def simplify(P,F,J,W,name,part,ratio,maxedge):
 P=P.astype(float);F=F.copy();n=len(P);nf=len(F);fn,area=normals(P,F)
 E=collections.defaultdict(list);vf=[set()for _ in range(n)];nbr=[set()for _ in range(n)]
 for t,f in enumerate(F):
  for u in f:vf[u].add(t)
  for u,v in zip(f,np.roll(f,-1)):
   E[tuple(sorted((int(u),int(v))))].append(t);nbr[u].add(v);nbr[v].add(u)
 protected=np.zeros(n,bool)
 # All source boundaries and sharply turning geometric edges are preserved; protect one-ring around semantic openings.
 for (u,v),w in E.items():
  if len(w)!=2 or fn[w[0]]@fn[w[1]]<.86:protected[[u,v]]=1
 if name.startswith('Head skin'):
  y=P[:,1];x=P[:,0];z=P[:,2]
  # Front eyes, brow/nose/lips, chin, neck/ear plane and immediate aperture ring.
  protected|=((z>.047)&(y<1.548)&(y>1.418))|(y<1.455)|(np.abs(x)>.067)&(y<1.540)
 if name.startswith('Connected glove'):
  side=-1 if name.endswith('L')else 1;origin=np.array([side*.331,.906,.015]);axis=np.array([side*.28,-.95,.03]);axis/=np.linalg.norm(axis)
  distal=(P-origin)@axis
  # Wrist and palm/finger flexion bands, thumb root, final fingertips; sparse shafts elsewhere.
  protected|=(distal<.007)|(distal>.108)|((distal>.048)&(distal<.078))
 if 'trousers' in name:
  y=P[:,1];protected|=(y>.85)|((y>.49)&(y<.59))|((y>.10)&(y<.18))
 if 'boot' in name.lower():
  y=P[:,1];protected|=(y<.105)|((y>.32)&(y<.40))
 # Protect vertices in sensitive interpolation transitions (and keep all retained original weights).
 protected|=((W[:,1]>.10)&(W[:,1]<.90)&(part=='body'))
 # Quadrics from all original incident planes; no new coordinate optimization.
 Q=np.zeros((n,4,4))
 faceq=np.c_[fn,-np.einsum('ij,ij->i',fn,P[F[:,0]])]
 fq=faceq[:,:,None]*faceq[:,None,:]*area[:,None,None]
 for j in range(3):np.add.at(Q,F[:,j],fq)
 alive=np.ones(n,bool);flive=np.ones(nf,bool);gen=np.zeros(n,int);H=np.c_[P,np.ones(n)]
 inf=np.zeros((n,len(g['skins'][0]['joints'])))
 for i in range(n):np.add.at(inf[i],J[i],W[i])
 heap=[];cnt=nf
 def candidate(u,v):
  if u==v or not alive[u]or not alive[v]or protected[u]or v not in nbr[u]:return
  if np.linalg.norm(P[u]-P[v])>maxedge:return
  if np.abs(inf[u]-inf[v]).sum()>.16:return
  q=Q[u]+Q[v];a=float(H[v]@q@H[v]);a=max(0,a)
  heapq.heappush(heap,(a,u,v,int(gen[u]),int(gen[v])))
 for u,v in E:candidate(u,v);candidate(v,u)
 target=max(80,int(nf*ratio));collapsed=0;counts=collections.Counter()
 while heap and cnt>target:
  cost,u,v,gu,gv=heapq.heappop(heap)
  if not alive[u]or not alive[v]or gen[u]!=gu or gen[v]!=gv or v not in nbr[u]or protected[u]:continue
  sharing=vf[u]&vf[v]
  if len(sharing)!=2:counts['boundary']+=1;continue
  other=set(int(x)for t in sharing for x in F[t] if x!=u and x!=v)
  if (nbr[u]&nbr[v])!=other:counts['link']+=1;continue
  tf=list(vf[u]-sharing);old=F[tf].copy();new=old.copy();new[new==u]=v
  if len(tf):
   on,oa=normals(P,old);nn,na=normals(P,new)
   if np.any(na<=1e-11)or np.any(np.einsum('ij,ij->i',on,nn)<.75):
    counts['normal']+=1;continue
  # Local exact connectivity update.
  affected=set(nbr[u])|set(nbr[v])|{u,v}
  for t in list(vf[u]):
   of=F[t].copy()
   for a in of:vf[a].discard(t)
   if t in sharing:flive[t]=False;cnt-=1
   else:
    F[t,F[t]==u]=v
    for a in F[t]:vf[a].add(t)
   affected.update(of);affected.update(F[t])
  alive[u]=False;Q[v]+=Q[u];vf[u].clear();nbr[u].clear()
  for a in affected:
   if alive[a]:nbr[a]=set(int(x) for t in vf[a] for x in F[t] if x!=a)
   gen[a]+=1
  for a in affected:
   if alive[a]:
    for b in nbr[a]:candidate(a,b);candidate(b,a)
  collapsed+=1
 I=F[flive];ids=np.unique(I);mp=np.full(n,-1,int);mp[ids]=np.arange(len(ids));return ids,mp[I],{'protectedV':int(protected.sum()),'collapsed':collapsed,'targetT':target,'vetoes':dict(counts),'maxEdge_m':maxedge}
B=bytearray();views=[];acc=[];mapped={}
def emit(a,source):
 a=np.asarray(a);a=np.ascontiguousarray(a);old=old_access[source];ov=old_views[old['bufferView']]
 view={'buffer':0,'byteOffset':len(B),'byteLength':a.nbytes}
 if 'target'in ov:view['target']=ov['target']
 views.append(view);B.extend(a.tobytes());B.extend(b'\0'*((-len(B))%4));x={k:v for k,v in old.items()if k not in ('bufferView','byteOffset','count','min','max')};x['bufferView']=len(views)-1;x['count']=len(a)
 if 'min'in old:x['min']=a.min(0).tolist();x['max']=a.max(0).tolist()
 acc.append(x);return len(acc)-1
def copyacc(i):
 if i not in mapped:mapped[i]=emit(get(i),i)
 return mapped[i]
records=[];st=time.monotonic()
for m in g['meshes']:
 x=m['primitives'][0];A=x['attributes'];P=get(A['POSITION']);F=get(x['indices']).reshape(-1,3).astype(int);J=get(A['JOINTS_0']);W=get(A['WEIGHTS_0']);part=m['extras']['semantic_part'];name=m['name'];start=time.monotonic()
 select=None;info={'method':'unchanged'}
 if part=='hair':ids,I,info=hair(P.astype(float),F);info['method']='native-section-adaptive'
 elif name.startswith('Head skin'):select=(.45,.014)
 elif name.startswith('Connected glove'):select=(.55,.007)
 elif part=='garment' and len(F)>90:
  # Keep thin small bands and applied trims; broad coat, sleeves, crop top and boots alone.
  if any(a in name for a in ['Long open','White tailored','dark high-neck','Tall fitted','Rolled outer']):select=(.50,.035)
 elif name.startswith('Continuous torso'):select=(.58,.040)
 elif name.startswith('Connected fitted flight trousers'):select=(.65,.030)
 elif part=='detail' and len(F)>160 and not any(a in name for a in ['Knee','Buckle','Cuff']):select=(.60,.012)
 if select:ids,I,info=simplify(P,F,J,W,name,part,*select);info['method']='protected-endpoint-qem'
 elif part!='hair':ids=np.arange(len(P));I=F
 if len(I)==len(F):
  x['attributes']={k:copyacc(v) for k,v in A.items()};x['indices']=copyacc(x['indices'])
 else:
  x['attributes']={k:emit(get(v)[ids],v)for k,v in A.items()};x['indices']=emit(I.astype(np.uint32).reshape(-1,1),x['indices'])
 records.append({'name':name,'part':part,'originalV':len(P),'V':len(ids),'originalT':len(F),'T':len(I),'retainedIds':ids.tolist()if len(ids)!=len(P) else None,'seconds':time.monotonic()-start,**info});print(name,len(F),'→',len(I),info['method'],flush=True)
for s in g['skins']:s['inverseBindMatrices']=copyacc(s['inverseBindMatrices'])
for a in g['animations']:
 for s in a['samplers']:
  s['input']=copyacc(s['input']);s['output']=copyacc(s['output'])
g['accessors']=acc;g['bufferViews']=views;g['buffers']=[{'byteLength':len(B)}];g['asset']['generator']+=' · one protected budget arm'
j=json.dumps(g,separators=(',',':'),allow_nan=False,ensure_ascii=True).encode();j+=b' '*((-len(j))%4);result=b'glTF'+struct.pack('<II',2,12+8+len(j)+8+len(B))+struct.pack('<I4s',len(j),b'JSON')+j+struct.pack('<I4s',len(B),b'BIN\0')+B;OUT.write_bytes(result)
z={'baseline':sha,'candidate':hashlib.sha256(result).hexdigest(),'bytes':len(result),'beforeT':sum(x['originalT']for x in records),'afterT':sum(x['T']for x in records),'beforeV':sum(x['originalV']for x in records),'afterV':sum(x['V']for x in records),'seconds':time.monotonic()-st,'meshes':records};OUT.with_suffix('.json').write_text(json.dumps(z,indent=2));print('RESULT',z['afterT'],z['seconds'],z['candidate'],flush=True)
