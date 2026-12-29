"""Semantic-preserving endpoint QEM on actual native PC body, one path/two fixed checkpoints."""
import numpy as np
import heapq,collections,json,time,hashlib
from pathlib import Path
D=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def repair(a):
 w=a['W'].copy();P=a['P'];F=a['F'];valid=np.isfinite(w).all(1);rep=[]
 for i in np.where(~valid)[0]:
  assert np.isnan(w[i]).all(),i
  u=np.unique(F[(F==i).any(1)]);j=u[valid[u]];k=int(j[np.argmin(np.linalg.norm(P[j]-P[i],axis=1))])
  w[i]=w[k];rep.append({'source_vertex':int(i),'source_neighbor':k,'distance_mm':float(np.linalg.norm(P[k]-P[i])*1000),'neighbor_joint_weights':{str(n):float(v)for n,v in enumerate(w[k])if v>0}})
 assert np.isfinite(w).all() and np.all(w.sum(1)>0) and (w>0).sum(1).max()<=4
 return w,rep
def topo(P,F):
 e=np.vstack([F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]]);E,iv,c=np.unique(np.sort(e,axis=1),axis=0,return_inverse=True,return_counts=True);sg=np.where(e[:,0]<e[:,1],1,-1);s=np.bincount(iv,weights=sg);v=np.unique(F);cr=np.cross(P[F[:,1]]-P[F[:,0]],P[F[:,2]]-P[F[:,0]]);ar=np.linalg.norm(cr,axis=1)
 return {'V':len(v),'T':len(F),'boundary':int((c==1).sum()),'nonmanifold':int((c>2).sum()),'same_dir_shared':int(((c==2)&(s!=0)).sum()),'degenerate':int((ar<1e-12).sum()),'duplicates':int(len(F)-len(np.unique(np.sort(F,axis=1),axis=0))),'Euler':len(v)-len(E)+len(F)}
def region_ids(W,F,names):
 reg=[('hand_digit',('Hand','Proximal','Intermediate','Distal')),('foot_toes',('Foot','Toe')),('leg',('UpperLeg','LowerLeg')),('arms',('UpperArm','LowerArm','Shoulder')),('neck',('Neck','Head')),('torso',('Hips','Spine','Chest','Breast'))];m=[]
 for _,tags in reg:m.append(W[:,[i for i,z in enumerate(names)if any(x in z for x in tags)]].sum(1))
 G=np.stack(m,1);r=G[F].mean(1).argmax(1);return {name:int((r==i).sum())for i,(name,_)in enumerate(reg)}
def locked(a,W,rep):
 P=a['P'];F=a['F'];B=a['bind'];names=list(a['joints']);UV=a['UV'];N=a['N']
 joints=[i for i,z in enumerate(names)if any(x in z for x in ('Hand','Proximal','Intermediate','Distal','Foot','Toe'))];semantic=W[:,joints].sum(1)>.2
 rads={'LowerArm':.045,'Hand':.04,'LowerLeg':.065,'Foot':.045,'UpperArm':.035,'UpperLeg':.055,'Neck':.027}
 for z,rad in rads.items():
  group=[z] if z=='Neck'else[z+'_L',z+'_R']
  for q in group:semantic|=np.linalg.norm(P-B[names.index(q)][:3,3],axis=1)<rad
 protect=semantic[F].any(1);lock=np.zeros(len(P),bool);lock[F[protect].ravel()]=True;semantic_lock=lock.copy()
 k=np.c_[F.ravel(),UV.reshape(-1,8)];cs=np.bincount(np.unique(k,axis=0)[:,0].astype(int),minlength=len(P));seam=cs>1;lock|=seam
 e=np.sort(np.vstack([F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]]),axis=1);ed,n=np.unique(e,axis=0,return_counts=True);bd=np.zeros(len(P),bool);bd[ed[n!=2].ravel()]=True;lock|=bd
 N=N.reshape(-1,3);idx=F.ravel();nn=np.zeros_like(P);np.add.at(nn,idx,N);nn/=np.maximum(np.linalg.norm(nn,axis=1,keepdims=True),1e-30);dot=np.einsum('ij,ij->i',N/np.maximum(np.linalg.norm(N,axis=1,keepdims=True),1e-30),nn[idx]);mn=np.ones(len(P));np.minimum.at(mn,idx,dot);split=mn<np.cos(np.radians(5));lock|=split
 lock[[x['source_vertex']for x in rep]]=True
 meta={'semantic_vertices':int(semantic.sum()),'semantic_locked_vertices':int(semantic_lock.sum()),'protected_directed_faces':int(protect.sum()),'UV_seam_locked_vertices':int(seam.sum()),'boundary_locked_vertices':int(bd.sum()),'normal_split_locked_vertices':int(split.sum()),'all_locked_vertices':int(lock.sum()),'potential_min_T_optimistic':int(len(F)-2*(len(P)-lock.sum()))}
 return lock,protect,meta
def reduce(a,W,lock,protect,targets):
 P=a['P'];F=a['F'];M=a['morphP'];V=P*1000;Flist=[tuple(map(int,f))for f in F];nf=len(Flist);alive=np.ones(len(P),bool);vf=[set()for _ in P]
 for fi,f in enumerate(Flist):
  for i in f:vf[i].add(fi)
 Q=np.zeros((len(P),4,4))
 for f in Flist:
  a,b,c=V[list(f)];n=np.cross(b-a,c-a);m=np.linalg.norm(n)
  if m<1e-10:continue
  n/=m;x=np.r_[n,-n@a];q=np.outer(x,x)
  for i in f:Q[i]+=q
 ver=np.zeros(len(P),np.int64);heap=[];counts=collections.Counter();hist=[];attrcache={};t0=time.monotonic()
 def neigh(i):return {x for fi in vf[i] for x in Flist[fi] if x!=i}
 def eligible(i,j):
  if not(alive[i] and alive[j] and not lock[i]and not lock[j] and len(vf[i]&vf[j])==2):return False
  k=tuple(sorted((i,j)))
  if k not in attrcache:attrcache[k]=bool(np.linalg.norm(V[i]-V[j])<=30 and np.abs(W[i]-W[j]).sum()<=.20 and np.linalg.norm(M[:,i]-M[:,j],axis=1).max()<=.025)
  return attrcache[k]
 def opts(i,j):
  q=Q[i]+Q[j];x=np.r_[V[i],1.];y=np.r_[V[j],1.]
  return sorted([(max(0,float(x@q@x)),i,j),(max(0,float(y@q@y)),j,i)])
 def push(i,j):
  if not eligible(i,j):return
  cost,keep,drop=opts(i,j)[0];heapq.heappush(heap,(cost,keep,drop,int(ver[keep]),int(ver[drop]),False))
 for i,j in np.unique(np.sort(np.vstack([F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]]),axis=1),axis=0):push(int(i),int(j))
 def verify(i,j,shared,affected):
  change=[];newkeys=set()
  for fi in affected-shared:
   row=Flist[fi];p=V[list(row)];old=np.cross(p[1]-p[0],p[2]-p[0]);rr=tuple(i if x==j else x for x in row);key=tuple(sorted(rr))
   if len(set(rr))!=3 or key in newkeys:return None
   newkeys.add(key);p=V[list(rr)];n=np.cross(p[1]-p[0],p[2]-p[0]);a=np.linalg.norm(old);b=np.linalg.norm(n)
   if a<1e-10 or b<max(1e-8,.15*a) or old@n/(a*b)<.85:return None
   change.append((fi,rr))
  return change
 saved={}
 while heap and nf>min(targets):
  cost,i,j,v1,v2,requeue=heapq.heappop(heap)
  if not eligible(i,j)or v1!=ver[i]or v2!=ver[j]:counts['stale_or_guard']+=1;continue
  shared=vf[i]&vf[j];ni=neigh(i);nj=neigh(j);op={x for fi in shared for x in Flist[fi]if x not in(i,j)}
  if len(op)!=2 or ni&nj!=op:counts['link_reject']+=1;continue
  affected=vf[i]|vf[j];ch=verify(i,j,shared,affected)
  if ch is None:
   if not requeue:
    q=Q[i]+Q[j];x=np.r_[V[j],1.];c=max(0,float(x@q@x));heapq.heappush(heap,(c,j,i,v2,v1,True))
   counts['normal_area_reject']+=1;continue
  touched=ni|nj|{i,j}
  for fi in affected:
   for k in Flist[fi]:vf[k].remove(fi)
  for fi in shared:Flist[fi]=None
  for fi,rr in ch:
   Flist[fi]=rr
   for k in rr:vf[k].add(fi)
  Q[i]+=Q[j];alive[j]=False;assert not vf[j];nf-=2;touched|=neigh(i)
  for k in touched:ver[k]+=1
  for k in sorted(touched):
   if alive[k]:
    for u in sorted(neigh(k)):push(k,u)
  hist.append((i,j,cost))
  if len(hist)%500==0:print('collapse',len(hist),'T',nf,'time',time.monotonic()-t0,flush=True)
  for T in targets:
   if T not in saved and nf<=T:
    ids=np.asarray([x for x,f in enumerate(Flist)if f is not None]);ff=np.asarray([Flist[x]for x in ids]);saved[T]=(ids,ff,len(hist))
    print('checkpoint',T,nf,flush=True)
 # Guard-limited final if target not reached, do not force.
 for T in targets:
  if T not in saved:
   ids=np.asarray([x for x,f in enumerate(Flist)if f is not None]);ff=np.asarray([Flist[x]for x in ids]);saved[T]=(ids,ff,len(hist))
 return saved,dict(counts),hist,time.monotonic()-t0
def main():
 pc=np.load(D/'PC-source-private.npz');mb=np.load(D/'Mobile-source-private.npz')
 W,rep=repair(pc);Wm,repm=repair(mb);lock,protect,meta=locked(pc,W,rep)
 print('Source repairs',rep,repm,'lock',meta,flush=True)
 r={'PC_original':topo(pc['P'],pc['F']),'Mobile_original':topo(mb['P'],mb['F']),'PC_regions':region_ids(W,pc['F'],list(pc['joints'])),'Mobile_regions':region_ids(Wm,mb['F'],list(mb['joints'])),'weight_repair':{'PC':rep,'Mobile':repm},'protected':meta,'checkpoints':{}}
 out,cts,hist,sec=reduce(pc,W,lock,protect,[13000,11800]);r['collapse_wall_seconds']=sec;r['rejections']=cts
 for k,(ids,F,num)in out.items():
  mp={int(fi):i for i,fi in enumerate(ids)};pf=np.where(protect)[0];assert all(i in mp for i in pf) and np.array_equal(F[[mp[i]for i in pf]],pc['F'][pf]);assert np.isin(np.where(lock)[0],np.unique(F)).all()
  q=topo(pc['P'],F);assert q['boundary']==r['PC_original']['boundary'] and q['nonmanifold']==r['PC_original']['nonmanifold'] and q['same_dir_shared']==r['PC_original']['same_dir_shared'] and q['Euler']==r['PC_original']['Euler']
  np.savez_compressed(D/f'PC-{k}-selection.npz',F=F,source_face_ids=ids,locked=lock,protected_faces=protect,collapse_history=np.array(hist[:num]))
  r['checkpoints'][str(k)]={**q,'target_reached':len(F)<=k,'region_faces':region_ids(W,F,list(pc['joints'])),'all_protected_directed_faces_exact':True,'all_locked_source_vertices_retained':True,'collapses':num,'selection_sha256':sha(D/f'PC-{k}-selection.npz')}
 print(r,flush=True);(D/'reduction-receipt.json').write_text(json.dumps(r,indent=2)+'\n')
if __name__=='__main__':main()
