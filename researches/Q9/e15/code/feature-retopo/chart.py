"""Feature-aligned chart from the actual frozen high fit, with no native interior truth."""
from pathlib import Path
import os
import numpy as np,json,time,hashlib,ast
D=Path(__file__).parent;W=D.parent;M=96
uv=np.load(W/'interface.npz')['boundaryUV']
# Import definitions only; no re-execution of original fitting or output writers.
s=ast.parse((Path(os.environ['ANIMAKE_HEAD_OPT_HELPERS']).resolve(strict=True)/'opt_head.py').read_text())
exec(compile(ast.Module(body=[q for q in s.body if isinstance(q,ast.FunctionDef) and q.name=='ear_clip'],type_ignores=[]),'earclip','exec'))
s=ast.parse((W/'mesher.py').read_text())
need={'cross','inside','boundary_dist','oriented','seed_triangles','split','quality','opposite','grid'}
exec(compile(ast.Module(body=[q for q in s.body if isinstance(q,ast.FunctionDef) and q.name in need],type_ignores=[]),'charthelpers','exec'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def edges(F):
 E={}
 for i,f in enumerate(F):
  for a,b in zip(f,np.roll(f,-1)):E.setdefault(tuple(sorted((int(a),int(b)))),[]).append(i)
 return E
def proper(a,b,c,d,P):
 return opposite(a,b,c,d,P) and opposite(c,d,a,b,P)
def insert(P,F,p):
 T=P[F];u=T[:,1]-T[:,0];v=T[:,2]-T[:,0];q=p-T[:,0];den=cross(u,v)
 x=cross(q,v)/den;y=cross(u,q)/den;bary=np.c_[1-x-y,x,y]
 hit=np.flatnonzero(np.min(bary,axis=1)>=-1e-9)
 if len(hit)==0 or len(hit)>2:return P,F,False
 n=len(P);new=np.vstack([P,p]);pieces=[]
 if len(hit)==1 and np.min(bary[hit[0]])>1e-9:
  f=F[hit[0]];pieces=[[f[a],f[(a+1)%3],n] for a in range(3)]
 elif len(hit)==2:
  for j in hit:
   a=int(np.argmin(bary[j]))
   if abs(bary[j,a])>1e-9:return P,F,False
   c=F[j,a];u=F[j,(a+1)%3];v=F[j,(a+2)%3];pieces.extend([[u,n,c],[n,v,c]])
 else:return P,F,False
 return new,np.vstack([np.delete(F,hit,axis=0),[oriented(t,new) for t in pieces]]),True
def select_features(U,F,P):
 E=edges(F);T=P[F];N=np.cross(T[:,1]-T[:,0],T[:,2]-T[:,0]);N/=np.linalg.norm(N,axis=1)[:,None]
 bd=boundary_dist(U);score={}
 for (a,b),ij in E.items():
  if len(ij)==2 and min(a,b)>=M and min(bd[a],bd[b])>3 and np.linalg.norm(U[a]-U[b])>=3.5:
   score[a,b]=float(np.degrees(np.arccos(np.clip(N[ij[0]]@N[ij[1]],-1,1))))
 cutoff=float(np.quantile(list(score.values()),.90));qual={k:v for k,v in score.items() if v>cutoff}
 adj={}
 for (a,b),v in qual.items():adj.setdefault(a,[]).append((b,v));adj.setdefault(b,[]).append((a,v))
 chosen=set();paths=[]
 for z in range(3):
  ranked=sorted(qual,key=lambda x:(-qual[x],x))
  seed=next((k for k in ranked if not(set(k)&chosen) and (not chosen or np.linalg.norm(U[list(k),None]-U[np.array(sorted(chosen))][None],axis=2).min()>=18)),None)
  if seed is None:break
  path=list(seed)
  while len(path)<8:
   cand=[]
   for side in (0,1):
    a,b=(path[0],path[1]) if side==0 else (path[-1],path[-2]);d=U[a]-U[b];d/=np.linalg.norm(d)
    for c,turn in adj[a]:
     if c in path or c in chosen:continue
     v=U[c]-U[a];dot=float(d@v/np.linalg.norm(v))
     if dot>=.3:cand.append((-turn,-dot,side,c))
   if not cand:break
   _,_,side,c=min(cand)
   if side==0:path.insert(0,c)
   else:path.append(c)
  chosen.update(path);paths.append(path)
 return paths,{'eligibleEdges':len(score),'thresholdP90Deg':cutoff,'aboveThresholdEdges':len(qual),'selectedPaths':len(paths),'featureVertices':len(chosen),'featureEdges':sum(len(p)-1 for p in paths),'selectedHighVertexIDs':paths,'selectedAnglesDeg':[[score[tuple(sorted(pair))] for pair in zip(p,p[1:])]for p in paths]}
def recover(P,F,targets):
 F=F.copy();locked={tuple(sorted((i,(i+1)%M)))for i in range(M)};counts=[]
 for a,b in targets:
  want=tuple(sorted((int(a),int(b))));n=0
  while True:
   E=edges(F)
   if want in E:break
   if n>=64:raise RuntimeError('64-crossing-flip constraint budget exhausted')
   options=[]
   for (c,d),ij in E.items():
    if len(ij)!=2 or (c,d) in locked or not proper(a,b,c,d,P):continue
    i,j=ij;e=next(int(x)for x in F[i]if x not in (c,d));f=next(int(x)for x in F[j]if x not in (c,d))
    if e==f or not proper(c,d,e,f,P) or tuple(sorted((e,f))) in E:continue
    F0,F1=oriented([e,f,c],P),oriented([f,e,d],P)
    options.append((proper(a,b,e,f,P),-min(quality(P,F0),quality(P,F1)),c,d,i,j,F0,F1))
   if not options:raise RuntimeError('no convex crossing edge available for constraint')
   *_,i,j,t0,t1=min(options,key=lambda x:x[:4]);F[i]=t0;F[j]=t1;n+=1
  counts.append(n);locked.add(want)
 return F,locked,counts
def improve_locked(P,T,locked):
 T=T.copy();total=0
 for _ in range(40):
  E=edges(T);used=set();n=0
  for (a,b),ij in E.items():
   if (a,b) in locked or len(ij)!=2 or used.intersection(ij):continue
   i,j=ij;c=next(int(v)for v in T[i]if v not in (a,b));d=next(int(v)for v in T[j]if v not in(a,b))
   if c==d or not proper(a,b,c,d,P) or tuple(sorted((c,d))) in E:continue
   u=oriented([c,d,a],P);v=oriented([d,c,b],P)
   if min(quality(P,u),quality(P,v))>min(quality(P,T[i]),quality(P,T[j]))+1e-8:T[i]=u;T[j]=v;used.update(ij);n+=1
  total+=n
  if n==0:break
 return T,total
if __name__=='__main__':
 st=time.monotonic();h=np.load(W/'candidate-B-dense-intermediate.npz');q=np.load(W/'dense-chart.npz');U,F=q['UV'],q['I'];P=h['P'];assert np.array_equal(h['I'],F[:,[0,2,1]])and np.array_equal(U[:M],uv)
 assert sha(W/'candidate-B-dense-intermediate.npz')=='8a1f365cde39cfad482dafd47abed9c0ca1cabaf656793d08558659f5029a772'
 paths,rec=select_features(U,F,P);rec['featureSelectionSeconds']=time.monotonic()-st
 status={'features':rec};print(rec,flush=True)
 assert len(paths)==3 and rec['featureVertices']>=12 and rec['featureEdges']>=10,'insufficient complete high-derived ridge paths'
 P=uv.copy();F=seed_triangles();mapid={}
 for path in paths:
  for k in path:
   mapid[k]=len(P);P,F,ok=insert(P,F,U[k]);assert ok,'ridge point insertion failed'
 targets=[(mapid[a],mapid[b])for path in paths for a,b in zip(path,path[1:])]
 pool=grid(2.5,.7,2.);good=np.ones(len(pool),bool)
 for a,b in targets:
  v=P[b]-P[a];delta=pool-P[a];t=np.clip(delta@v/(v@v),0,1);good&=(np.linalg.norm(delta-t[:,None]*v,axis=1)>1e-6)
 pool=pool[good];mind=np.linalg.norm(pool[:,None]-P[None],axis=2).min(1);mind=np.minimum(mind,boundary_dist(pool))
 while len(P)<M+52 and len(pool):
  j=int(np.argmax(mind));p=pool[j];pool=np.delete(pool,j,axis=0);mind=np.delete(mind,j);P,F,ok=insert(P,F,p)
  if ok:mind=np.minimum(mind,np.linalg.norm(pool-p,axis=1))
 assert len(P)==148
 F,locked,counts=recover(P,F,targets);F,num=improve_locked(P,F,locked)
 E=edges(F);expected={tuple(sorted((i,(i+1)%M)))for i in range(M)};bd={e for e,ij in E.items()if len(ij)==1};a=P[F];ar=cross(a[:,1]-a[:,0],a[:,2]-a[:,0]);qual=min(quality(P,t)for t in F)
 es=list(E);crosses=0
 for u,(a,b) in enumerate(es):
  for c,d in es[u+1:]:
   if len({a,b,c,d})==4 and proper(a,b,c,d,P):crosses+=1
 status.update({'V':len(P),'T':len(F),'boundary':len(bd),'Euler':len(P)-len(E)+len(F),'minDoubleAreaPx2':float(ar.min()),'minQuality':float(qual),'nonlocalProjectedCrossings':crosses,'recoveryFlips':counts,'qualityFlips':num,'retopoSeconds':time.monotonic()-st-rec['featureSelectionSeconds'],'featureConstraintsRetained':all(tuple(sorted(k))in E for k in targets),'boundaryExact':bool(np.array_equal(P[:M],uv))})
 status['gate']=bool(len(F)==198 and bd==expected and max(map(len,E.values()))==2 and status['Euler']==1 and ar.min()>2 and qual>=.03 and crosses==0 and status['featureConstraintsRetained']and status['boundaryExact'])
 (D/'chart-receipt.json').write_text(json.dumps(status,indent=2)+'\n');print(status,flush=True)
 if status['gate']:np.savez(D/'chart-C.npz',UV=P,I=F,featureEdges=np.asarray(targets,int))
 else:raise SystemExit('prelocked planar chart gate failed; no fit')
