"""One hard-boundary constrained geometry QEM outside existing semantic carrier patch."""
import argparse,json,hashlib,time,heapq,collections
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];H=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def topo(P,F):
 E=np.concatenate([F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]]);U,iv,ct=np.unique(np.sort(E,axis=1),axis=0,return_inverse=True,return_counts=True);s=np.where(E[:,0]<E[:,1],1,-1);sumdir=np.bincount(iv,weights=s)
 used=np.unique(F);d=np.linalg.norm(np.cross(P[F[:,1]]-P[F[:,0]],P[F[:,2]]-P[F[:,0]]),axis=1)
 return dict(V=len(used),T=len(F),E=len(U),Euler=int(len(used)-len(U)+len(F)),nonTwo=int((ct!=2).sum()),orientationBad=int((sumdir!=0).sum()),duplicateFaces=int(len(F)-len(np.unique(np.sort(F,axis=1),axis=0))),minDoubleAreaMm2=float(d.min()*1e6),finite=bool(np.isfinite(P[used]).all()))
def key(a,b):return (a,b) if a<b else (b,a)
def build(c,P):
 low=np.asarray(c['faces'],int);nv=len(c['vertices']);E={};incident=collections.defaultdict(list)
 for fi,f in enumerate(low):
  for a,b in zip(f,np.roll(f,-1)):
   e=key(int(a),int(b))
   if e not in E:E[e]=len(E)
   incident[e].append(fi)
 assert all(len(v)==2 for v in incident.values())
 loops=np.unique([a for rings in c['loops'].values() for r in rings for a in r]);mask=np.isin(low,loops).any(1)
 boundary={e for e,ab in incident.items() if mask[ab[0]]!=mask[ab[1]]};center0=nv+len(E)
 locked=set(np.unique(low[mask]).tolist());F=[];protected_tris=[]
 for fi,f in enumerate(low):
  a,b,c0,d=map(int,f)
  if mask[fi]:
   protected_tris.extend([len(F),len(F)+1]);F.extend([(a,b,c0),(a,c0,d)])
  else:
   ctr=center0+fi
   for i,v in enumerate(f):
    a0=int(v);b0=int(f[(i+1)%4]);e=key(a0,b0)
    if e in boundary:F.append((a0,b0,ctr))
    else:
     m=nv+E[e];F.extend([(a0,m,ctr),(m,b0,ctr)])
 F=np.asarray(F,int);return F,locked,np.asarray(protected_tris,int),boundary,dict(protectedLowQuads=int(mask.sum()),namedLoopUnique=len(loops),lockedVertices=len(locked),protectedTriangles=len(protected_tris),seamEdges=len(boundary),seamVertices=len(set(x for e in boundary for x in e)),initialExteriorTriangles=len(F)-len(protected_tris),initialTriangles=len(F))
def qem(P,F,locked,target):
 # mm centered for finite plane accumulation. Original protected rows later copied exactly.
 origin=P[np.unique(F)].mean(0);V=(P.astype(float)-origin)*1000;NF=len(F);Flist=[tuple(map(int,t)) for t in F];alive=np.ones(len(V),bool);used=np.unique(F);alive[:]=False;alive[used]=True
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
 def allowed(i,j):return alive[i] and alive[j] and i not in locked and j not in locked and len(vf[i]&vf[j])==2
 def options(i,j):
  q=Q[i]+Q[j];opts=[]
  try:
   if np.linalg.cond(q[:3,:3])<1e12:
    x=np.linalg.solve(q[:3,:3],-q[:3,3])
    if np.isfinite(x).all():opts.append((0,x))
  except np.linalg.LinAlgError:pass
  opts.extend([(1,V[i].copy()),(2,V[j].copy()),(3,(V[i]+V[j])*.5)])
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
  V[i]=x;Q[i]+=Q[j];alive[j]=False;assert not vf[j];nfaces-=2
  affectedVerts|=neigh(i)
  for v in affectedVerts:ver[v]+=1
  for v in sorted(affectedVerts):
   if alive[v]:
    for u in sorted(neigh(v)):push(v,u)
  history.append((i,j,c,k))
  if len(history)%300==0:print('collapse',len(history),'faces',nfaces,'elapsed',time.monotonic()-start,flush=True)
 ids=np.asarray([i for i,f in enumerate(Flist) if f is not None],int);T=np.asarray([Flist[i] for i in ids],int);oldids=np.unique(T);mp=np.full(len(P),-1,int);mp[oldids]=np.arange(len(oldids));Qout=np.asarray(V[oldids]/1000+origin,np.float32)
 lockmask=np.isin(oldids,list(locked));Qout[lockmask]=P[oldids[lockmask]]
 return Qout,mp[T],ids,oldids,mp,history,dict(reachedBudget=nfaces==target,actualT=nfaces,collapses=len(history),rejectionCounts=dict(counts),wallSeconds=time.monotonic()-start,maxHeapRemaining=len(heap))
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--cage',type=Path,required=True);a=ap.parse_args();pr=json.load(open(H/'protocol.json'));assert sha(ROOT/'candidate'/'freeze.json')==pr['originalABFreezeSHA256']
 c=json.load(open(a.cage));assert sha(a.cage)=='00778d8994c5ae32021b5f31111ce278234945dc72e6c8760c44b923a45e21a3'
 d=np.load(ROOT/'source'/'source-private.npz');P=d['P'];F,locked,protected,boundary,meta=build(c,P);before=topo(P,F)
 assert meta['protectedTriangles']==2788 and meta['lockedVertices']==1452 and meta['seamEdges']==114
 assert before['Euler']==2 and before['nonTwo']==0 and before['orientationBad']==0 and before['duplicateFaces']==0 and before['minDoubleAreaMm2']>0,(before,meta)
 print('Initial',meta,before,flush=True)
 Q,T,ids,old,mp,hist,diag=qem(P,F,locked,pr['budget']);after=topo(Q,T);lockrows=mp[np.array(sorted(locked))];assert np.array_equal(Q[lockrows],P[np.array(sorted(locked))])
 retained={int(x):j for j,x in enumerate(ids)};assert all(int(x) in retained for x in protected);pf=T[[retained[int(x)] for x in protected]];assert np.array_equal(old[pf],F[protected])
 seam=np.asarray(sorted(boundary),int);seam2=mp[seam];assert np.all(seam2>=0)
 edges=np.sort(np.concatenate([T[:,[0,1]],T[:,[1,2]],T[:,[2,0]]]),axis=1);U,ct=np.unique(edges,axis=0,return_counts=True);table={tuple(x):n for x,n in zip(U,ct)};assert all(table[tuple(sorted(x))]==2 for x in seam2)
 loops={k:[[int(mp[i]) for i in r] for r in v] for k,v in c['loops'].items()};assert all(i>=0 for rs in loops.values() for r in rs for i in r)
 np.savez_compressed(H/'C-geometry-private.npz',P=Q,I=T,oldSourceIDs=old,protectedFaceIndices=np.asarray([retained[int(x)] for x in protected]),lockedSourceIDs=np.asarray(sorted(locked)),lockedCandidateIDs=lockrows,seamLowSourceIDs=seam,seamCandidateIDs=seam2,collapseHistory=np.asarray(hist,float))
 (H/'C-loops-private.json').write_text(json.dumps(loops,indent=2))
 r=dict(scope='Fixed protected semantic B region; one constrained geometry-only QEM outside',protocolSHA256=sha(H/'protocol.json'),initial=meta,initialTopology=before,optimization=diag,finalTopology=after,protectedVerticesExact=True,protectedDirectedFacesExact=True,allSeamEdgesIncidenceTwo=True,all47LoopsRemapped=True,actualPrivateGeometrySHA256=sha(H/'C-geometry-private.npz'))
 (H/'geometry-receipt.json').write_text(json.dumps(r,indent=2));print(r,flush=True)
if __name__=='__main__':main()
