def qem(P,F,locked,target,U,J,W):
 # mm centered for finite plane accumulation. Original protected rows later copied exactly.
 lineage=np.arange(len(P));origin=P[np.unique(F)].mean(0);V=(P.astype(float)-origin)*1000;NF=len(F);Flist=[tuple(map(int,t)) for t in F];alive=np.ones(len(V),bool);used=np.unique(F);alive[:]=False;alive[used]=True
 vf=[set() for _ in V]
 for fi,f in enumerate(Flist):
  for i in f:vf[i].add(fi)
 Q=np.zeros((len(V),4,4),float)
 for f in Flist:
  a,b,c=V[list(f)];n=np.cross(b-a,c-a);n/=np.linalg.norm(n);r=np.r_[n,-n@a];q=np.outer(r,r)
  for i in f:Q[i]+=q
 ver=np.zeros(len(V),np.int64);heap=[];nfaces=NF;history=[];counts=collections.Counter()
 def neigh(i):
  return set(x for fi in vf[i] for x in Flist[fi] if x!=i) if vf[i] else set()
 def allowed(i,j):return alive[i] and alive[j] and i not in locked and j not in locked and len(vf[i]&vf[j])==2 and np.linalg.norm(V[i]-V[j])<=9.0 and np.max(np.abs(U[lineage[i]]-U[lineage[j]]))<=.035 and np.array_equal(J[lineage[i]],J[lineage[j]]) and np.max(np.abs(W[lineage[i]]-W[lineage[j]]))<=1e-7
 def options(i,j):
  q=Q[i]+Q[j];opts=[]
  # Endpoint-only candidate; preserve the source row lineage (UV/skin/N unchanged).
  opts.extend([(1,V[i].copy()),(2,V[j].copy())])
  zz=[]
  for k,x in opts:
   v=np.r_[x,1.];cost=max(0.,float(v@q@v));zz.append((cost,k,x))
  return sorted(zz,key=lambda x:(x[0],x[1]))
 def push(i,j):
  i,j=key(i,j)
  if not allowed(i,j):return
  x=options(i,j)[0];heapq.heappush(heap,(x[0],i,j,int(ver[i]),int(ver[j]),0,x[1],tuple(x[2].tolist())))
 for a,b in np.unique(np.sort(np.concatenate([F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]]),axis=1),axis=0):push(int(a),int(b))
 def validate(i,j,x,shared,affected):
  changes=[]
  for fi in affected-shared:
   f=Flist[fi];T=V[list(f)];old=np.cross(T[1]-T[0],T[2]-T[0]);n=tuple(i if k==j else k for k in f)
   if len(set(n))!=3:return None
   TT=np.asarray([x if k==i else V[k] for k in n]);new=np.cross(TT[1]-TT[0],TT[2]-TT[0]);a=np.linalg.norm(old);b=np.linalg.norm(new)
   if b<=1e-8 or a<=1e-8 or (old@new)/(a*b)<.10:return None
   changes.append((fi,n))
  return changes
 start=time.monotonic()
 while nfaces>target and heap:
  cost,i,j,vi,vj,validated,ord0,X=heapq.heappop(heap)
  if vi!=ver[i] or vj!=ver[j] or not allowed(i,j):counts['stale']+=1;continue
  shared=vf[i]&vf[j];ni=neigh(i);nj=neigh(j);op=set(x for fi in shared for x in Flist[fi] if x not in [i,j])
  if len(op)!=2 or ni&nj!=op:counts['linkReject']+=1;continue
  affected=vf[i]|vf[j];chosen=None
  if validated:
   x=np.asarray(X,float);ch=validate(i,j,x,shared,affected)
   if ch is not None:chosen=(cost,ord0,x,ch)
  else:
   for c,k,x in options(i,j):
    ch=validate(i,j,x,shared,affected)
    if ch is not None:chosen=(c,k,x,ch);break
  if chosen is None:counts['normalAreaReject']+=1;continue
  c,k,x,changes=chosen
  # Preserve correct greedy priority after rejecting an invalid lower-cost placement.
  if not validated and c>cost+1e-10:
   heapq.heappush(heap,(c,i,j,vi,vj,1,k,tuple(x.tolist())));counts['fallbackRequeued']+=1;continue
  affectedVerts=set(ni)|set(nj)|{i,j}
  for fi in affected:
   for v in Flist[fi]:vf[v].remove(fi)
  for fi in shared:Flist[fi]=None
  for fi,n in changes:
   Flist[fi]=n
   for v in n:vf[v].add(fi)
  lineage[i]=lineage[j] if k==2 else lineage[i];V[i]=x;Q[i]+=Q[j];alive[j]=False;assert not vf[j];nfaces-=2
  affectedVerts|=neigh(i)
  for v in affectedVerts:ver[v]+=1
  for v in sorted(affectedVerts):
   if alive[v]:
    for u in sorted(neigh(v)):push(v,u)
  history.append((i,j,c,k))
  if len(history)%300==0:print('collapse',len(history),'faces',nfaces,'elapsed',time.monotonic()-start,flush=True)
 ids=np.asarray([i for i,f in enumerate(Flist) if f is not None],int);T=np.asarray([Flist[i] for i in ids],int);oldids=np.unique(T);mp=np.full(len(P),-1,int);mp[oldids]=np.arange(len(oldids));Qout=np.asarray(V[oldids]/1000+origin,np.float32)
 lockmask=np.isin(oldids,list(locked));Qout[:]=P[lineage[oldids]];Qout[lockmask]=P[oldids[lockmask]]
 return Qout,mp[T],ids,oldids,mp,history,lineage[oldids],dict(reachedBudget=nfaces==target,actualT=nfaces,collapses=len(history),rejectionCounts=dict(counts),wallSeconds=time.monotonic()-start,maxHeapRemaining=len(heap))