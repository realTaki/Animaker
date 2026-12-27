from __future__ import annotations
import os, sys, json, math, hashlib, time
from pathlib import Path
from collections import Counter
import numpy as np
from scipy.optimize import minimize, Bounds, LinearConstraint
from scipy import sparse
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'animaker-manju-62/base/qa'))
from strict_crossing_gate import exact
N=49; AROUND=12; Y=np.linspace(0,1.2,N); DY=Y[1]-Y[0]; WMAX=.036; CLEAR=.008; SLOPE=.75; SEP=2*WMAX*(1+SLOPE)+CLEAR; LAMBDA=.0015
FIX=np.r_[np.arange(7),np.arange(N-5,N)]
CASES=[
 dict(name='two-short',split='fit',n=2,starts=[-.10,.065],knotsY=[-.03,.43,.46,.58,.61,1.23],knotsX=[-.25,-.25,-.10,-.10,-.25,-.25],right=.40),
 dict(name='three-high',split='fit',n=3,starts=[-.165,0,.165],knotsY=[-.03,.45,.49,.64,.68,1.23],knotsX=[-.27,-.27,-.015,-.015,-.27,-.27],right=.42),
 dict(name='three-shifted',split='holdout',n=3,starts=[-.165,0,.165],knotsY=[-.03,.56,.61,.67,.73,.78,1.23],knotsX=[-.27,-.27,-.035,-.02,-.02,-.27,-.27],right=.405),
 dict(name='three-infeasible',split='negative',n=3,starts=[-.165,0,.165],knotsY=[-.03,.45,.49,.64,.68,1.23],knotsX=[-.27,-.27,.10,.10,-.27,-.27],right=.28)
]
def smooth(t):t=np.clip(t,0,1);return t*t*(3-2*t)
T=Y/1.2
W=WMAX*(.72+.28*np.sin(np.pi*T))*(1-.82*smooth((T-.88)/.12))
TH=np.minimum(.014,.4*W)
def desired(c): return np.array([x+.009*np.sin(2*np.pi*T+.35*i)*np.sin(np.pi*T)**2 for i,x in enumerate(c['starts'])])
def wall(c,y):return np.interp(y,c['knotsY'],c['knotsX'])
def envelope(c):
 lo=[]
 for y in Y:
  a,b=y-WMAX,y+WMAX; q=[a,b]+[k for k in c['knotsY'] if a<=k<=b];lo.append(float(max(wall(c,np.array(q)))+WMAX+CLEAR))
 return np.asarray(lo),np.full(N,c['right']-WMAX-CLEAR)
def signed(p,f):
 Q=p[f];return float(np.einsum('ij,ij->i',Q[:,0],np.cross(Q[:,1],Q[:,2])).sum()/6)
def outward(p,f):
 f=np.asarray(f,int).copy()
 if signed(p,f)<0:f[:,[1,2]]=f[:,[2,1]]
 assert signed(p,f)>0
 return f
def ribbon(x):
 # Centered differences inside free region; one-sided within the fixed
 # endpoint blocks at their interfaces preserves the original physical root
 # and tip ring positions exactly. Same rule in all arms and original.
 slope=np.gradient(x,DY,edge_order=1)
 slope[6]=(x[6]-x[5])/DY
 slope[N-5]=(x[N-4]-x[N-5])/DY
 tang=np.c_[slope,np.ones(N),np.zeros(N)];tang/=np.linalg.norm(tang,axis=1)[:,None]
 side=np.c_[np.ones(N),-slope,np.zeros(N)];side/=np.linalg.norm(side,axis=1)[:,None]
 z=np.array([0.,0.,1.]);center=np.c_[x,Y,np.zeros(N)];angle=np.arange(AROUND)/AROUND*2*np.pi
 p=(center[:,None,:]+W[:,None,None]*side[:,None,:]*np.cos(angle)[None,:,None]+TH[:,None,None]*z[None,None,:]*np.sin(angle)[None,:,None]).reshape(-1,3)
 p=np.r_[p,center[[0,-1]]];f=[]
 for i in range(N-1):
  for j in range(AROUND):
   a=i*AROUND+j;b=i*AROUND+(j+1)%AROUND;c=a+AROUND;d=b+AROUND;f.extend([(a,b,c),(b,d,c)])
 for j in range(AROUND):
  a=j;b=(j+1)%AROUND;f.extend([(N*AROUND,b,a),(N*AROUND+1,a+(N-1)*AROUND,b+(N-1)*AROUND)])
 f=outward(p,f)
 # Independent geometric section check: opposed actual positions verify width and thickness.
 s=p[:N*AROUND].reshape(N,AROUND,3)
 rw=np.linalg.norm(s[:,0]-s[:,AROUND//2],axis=1)/2;rh=np.linalg.norm(s[:,AROUND//4]-s[:,3*AROUND//4],axis=1)/2
 assert np.max(abs(rw-W))<1e-12 and np.max(abs(rh-TH))<1e-12 and np.max(abs((tang*side).sum(1)))<1e-12
 return p,f,dict(widthMaxError=float(max(abs(rw-W))),thicknessMaxError=float(max(abs(rh-TH))),frameOrthogonalityMax=float(max(abs((tang*side).sum(1)))))
def wall_mesh(y,x0,x1,z=.075):
 y=np.asarray(y);x0=np.broadcast_to(x0,y.shape);x1=np.broadcast_to(x1,y.shape);assert np.all(x0<x1)
 p=np.array([[a,v,-z],[b,v,-z],[b,v,z],[a,v,z]] for a,b,v in zip(x0,x1,y)) if False else np.asarray([q for a,b,v in zip(x0,x1,y) for q in [[a,v,-z],[b,v,-z],[b,v,z],[a,v,z]]],float)
 f=[]
 for i in range(len(y)-1):
  for j in range(4):
   a=i*4+j;b=i*4+(j+1)%4;c=a+4;d=b+4;f.extend([(a,b,c),(b,d,c)])
 f.extend([(0,2,1),(0,3,2),(len(p)-4,len(p)-3,len(p)-2),(len(p)-4,len(p)-2,len(p)-1)])
 return p,outward(p,f)
def build(c,X):
 names=[f'ribbon-{i}'for i in range(c['n'])]+['root','left-wall','right-wall']
 parts=[ribbon(x)for x in X];p0=[x[0]for x in parts];f0=[x[1]for x in parts];root=wall_mesh([-.025,.05],min(c['starts'])-.052,max(c['starts'])+.052,z=.05);left=wall_mesh(c['knotsY'],-.50,c['knotsX']);right=wall_mesh([-.03,1.23],c['right'],.60)
 P=p0+[root[0],left[0],right[0]];F=f0+[root[1],left[1],right[1]]
 return names,P,F,[x[2]for x in parts]
def pairs(names,P,F):
 off=np.cumsum([0]+[len(p)for p in P]);v=np.concatenate(P);f=np.concatenate([x+off[i]for i,x in enumerate(F)]);labels=np.repeat(np.arange(len(F)),[len(f0)for f0 in F]);loc=np.concatenate([np.arange(len(f0))for f0 in F]);q=exact(v,f,np.ones(len(f),bool));return {(names[i],int(loc[a]),names[j],int(loc[b]))for(a,b),(i,j)in zip(q,labels[q])}
def isroot(q): return ('root' in [q[0],q[2]])and any(x.startswith('ribbon-')for x in [q[0],q[2]])
def topology(P,F):
 out=[]
 for p,f in zip(P,F):
  e=Counter();direct=Counter()
  for a,b,c in f:
   for i,j in [(a,b),(b,c),(c,a)]:e[tuple(sorted([i,j]))]+=1;direct[(i,j)]+=1
  q=p[f];n=np.cross(q[:,1]-q[:,0],q[:,2]-q[:,0]);l=np.linalg.norm(n,axis=1)
  out.append(dict(vertices=len(p),triangles=len(f),edgeIncidenceBad=sum(x!=2 for x in e.values()),windingBad=sum(direct[(i,j)]!=1 or direct[(j,i)]!=1 for i,j in e),minArea=float(l.min()/2),normalsFinite=bool(np.isfinite(n/np.maximum(l[:,None],1e-30)).all()),volume=signed(p,f)))
 return out
def hard(c,X,lo,hi):
 # Pair wall corridor feasibility preflight at every station.
 if np.any(lo+(c['n']-1)*SEP>hi+1e-12):return None,'station corridor infeasible'
 q=X.copy()
 for i in range(c['n']):
  q[i]=np.maximum(q[i],lo if i==0 else q[i-1]+SEP)
 # A left-to-right displacement policy may reject a candidate when a right
 # wall would require shifting authored desired positions left; declared.
 if np.any(q>hi+1e-12):return None,'hard local right bound infeasible'
 if np.any(q[:,FIX]!=X[:,FIX]):return None,'hard local fixed anchor conflict'
 return q,'ok'
def feasibility(c,X,lo,hi,q,global_constraint):
 v={'left':float(max(0,np.max(lo[None,:]-q))), 'right':float(max(0,np.max(q-hi[None,:]))),'separation':float(max(0,np.max(SEP-np.diff(q,axis=0)))),'fixed':float(np.max(abs(q[:,FIX]-X[:,FIX]))),'maxSlope':float(np.max(abs(np.diff(q,axis=1)/DY)))}
 v['slopeViolation']=float(max(0,v['maxSlope']-SLOPE));v['feasible']=max(v['left'],v['right'],v['separation'],v['fixed'],v['slopeViolation']if global_constraint else 0)<1e-7
 return v
def coupled(c,X,lo,hi,initial,lam):
 n=c['n'];shape=(n,N);K=n*N
 rows=[];low=[];high=[]
 for i in range(n-1):
  for j in range(N):
   z=np.zeros(K);z[(i+1)*N+j]=1;z[i*N+j]=-1;rows.append(z);low.append(SEP);high.append(np.inf)
 for i in range(n):
  for j in range(N-1):
   z=np.zeros(K);z[i*N+j+1]=1;z[i*N+j]=-1;rows.append(z);low.append(-SLOPE*DY);high.append(SLOPE*DY)
 ll=np.tile(lo,(n,1));uu=np.tile(hi,(n,1));ll[:,FIX]=uu[:,FIX]=X[:,FIX]
 M=np.array(rows);lb=np.array(low);ub=np.array(high)
 def loss(x):
  q=x.reshape(shape);e=q-X;d=np.diff(q,n=2,axis=1)/DY**2
  return float(np.mean(e**2)+lam*np.mean(d**2))
 def gradient(x):
  q=x.reshape(shape);e=q-X;d=np.diff(q,n=2,axis=1);grad=2*e/K
  g=2*lam*d/(d.size*DY**4);grad[:,:-2]+=g;grad[:,1:-1]-=2*g;grad[:,2:]+=g
  return grad.ravel()
 result=minimize(loss,initial.ravel(),jac=gradient,bounds=Bounds(ll.ravel(),uu.ravel()),constraints=[LinearConstraint(M,lb,ub)],method='SLSQP',options={'maxiter':180,'ftol':1e-11,'disp':False})
 q=result.x.reshape(shape);v=feasibility(c,X,lo,hi,q,True)
 return q,dict(success=bool(result.success),message=str(result.message),iterations=int(result.nit),objective=float(result.fun),constraints=v)
def metrics(c,X,x,lo,hi,original,rootSet,method):
 t=time.perf_counter();names,P,F,section=build(c,x);oldNames,OP,OF,_=original
 assert names==oldNames and all(np.array_equal(a,b)for a,b in zip(F,OF))
 fixedOK=True;vcount=N*AROUND
 for p,q in zip(P[:c['n']],OP[:c['n']]):
  fixedOK&=np.array_equal(p[:vcount].reshape(N,AROUND,3)[FIX],q[:vcount].reshape(N,AROUND,3)[FIX])and np.array_equal(p[-2:],q[-2:])
 R=pairs(names,P,F);root={q for q in R if isroot(q)};other=R-root
 md=[];mins=[]
 for p,q,f in zip(P[:c['n']],OP[:c['n']],F[:c['n']]):
  v=p[f];w=q[f];a=np.cross(v[:,1]-v[:,0],v[:,2]-v[:,0]);b=np.cross(w[:,1]-w[:,0],w[:,2]-w[:,0]);md.append(float(np.min((a*b).sum(1)/(np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1)))))
  s=p[:vcount].reshape(N,AROUND,3);mid=(s[1:]+s[:-1])/2;sample=np.r_[s.reshape(-1,3),mid.reshape(-1,3),p[-2:]]
  mins.append([float(min(sample[:,0]-wall(c,sample[:,1]))),float(min(c['right']-sample[:,0]))])
 topics=topology(P,F)
 turns=[]
 for row in x:
  D=np.c_[np.diff(row),np.full(N-1,DY)];D/=np.linalg.norm(D,axis=1)[:,None]
  u=np.degrees(np.arccos(np.clip((D[:-1]*D[1:]).sum(1),-1,1)));assert len(u)==N-2
  # turn at ring j corresponds u[j-1]
  turns.append(u[6:N-6])
 turn=np.concatenate(turns);f0=feasibility(c,X,lo,hi,x,method!='hard-local');disp=x-X
 geometryOK=bool(fixedOK and root==rootSet and not other and min(md)>0 and min(min(a)for a in mins)>=-1e-8 and all(q['edgeIncidenceBad']==0 and q['windingBad']==0 and q['minArea']>1e-12 and q['normalsFinite'] and q['volume']>0 for q in topics))
 return dict(method=method,feasibility=f0,displacementRMS=float(np.sqrt(np.mean(disp**2))),displacementMax=float(np.max(abs(disp))),maxTurn=float(max(turn)),p95Turn=float(np.percentile(turn,95)),meanSquaredSecondDerivative=float(np.mean((np.diff(x,n=2,axis=1)/DY**2)**2)),minimumPairCenterSeparation=float(np.min(np.diff(x,axis=0))),section=section,topology=topics,normalDotMin=min(md),fixedPhysicalGeometryExact=bool(fixedOK),rootContactCount=len(root),rootPairIDsExact=root==rootSet,rootNew=len(root-rootSet),rootRemoved=len(rootSet-root),nonrootCrossCount=len(other),nonrootCrossPairs=sorted(other),nonrootCategories=dict(Counter('/'.join(sorted([q[0],q[2]]))for q in other)),actualWallMinByRibbon=mins,totalTriangles=sum(len(f)for f in F),totalVertices=sum(len(p)for p in P),geometryOK=geometryOK,gateSeconds=time.perf_counter()-t,centerX=x.tolist())
def main():
 results=[]
 for c in CASES:
  X=desired(c);lo,hi=envelope(c);original=build(c,X);rootSet={q for q in pairs(*original[:3])if isroot(q)};assert len(rootSet)>0,'fixture root contact absent'
  entry=dict(case=c,rootReferencePairs=sorted(rootSet),methods=[])
  begin=time.perf_counter();q,msg=hard(c,X,lo,hi);dt=time.perf_counter()-begin
  if q is None:
   for method in ['hard-local','hard-feasible','coupled-smooth']:entry['methods'].append(dict(method=method,status='infeasible',reason=msg,analyticCorridorMaxViolation=float(max(0,np.max(lo+(c['n']-1)*SEP-hi))),solveSeconds=dt))
   results.append(entry);print(c['name'],'infeasible',msg,flush=True);continue
  r=metrics(c,X,q,lo,hi,original,rootSet,'hard-local');r.update(status='evaluated',solveSeconds=dt);entry['methods'].append(r);print(c['name'],r['method'],'turn',r['maxTurn'],'strict',r['nonrootCrossCount'],'wall',r['actualWallMinByRibbon'],'ok',r['geometryOK'],flush=True)
  for method,lam in [('hard-feasible',0.),('coupled-smooth',LAMBDA)]:
   t=time.perf_counter();p,diagnostic=coupled(c,X,lo,hi,q,lam);dt=time.perf_counter()-t
   if not diagnostic['success'] or not diagnostic['constraints']['feasible']:
    r=dict(method=method,status='solver_failed',solveSeconds=dt,diagnostic=diagnostic);print(c['name'],method,'solver failed',diagnostic,flush=True)
   else:
    r=metrics(c,X,p,lo,hi,original,rootSet,method);r.update(status='evaluated',solveSeconds=dt,diagnostic=diagnostic);print(c['name'],method,'turn',r['maxTurn'],'strict',r['nonrootCrossCount'],'wall',r['actualWallMinByRibbon'],'ok',r['geometryOK'],flush=True)
   entry['methods'].append(r)
  results.append(entry)
 decision=[]
 for c in results:
  records=c['methods'];a,b,d=records
  if c['case']['split']=='negative':ok=all(r['status']=='infeasible'for r in records);decision.append(dict(case=c['case']['name'],negative=ok));continue
  if d['status']!='evaluated':decision.append(dict(case=c['case']['name'],pass_case=False,reason=d['status']));continue
  checks=dict(geometry=d['geometryOK'],algebraic=d['feasibility']['feasible'],maxTurn=d['maxTurn']<=.75*a['maxTurn'],p95=d['p95Turn']<=a['p95Turn'],rms=d['displacementRMS']<=2*a['displacementRMS'])
  decision.append(dict(case=c['case']['name'],pass_case=all(checks.values()),checks=checks,hardLocalGeometry=a['geometryOK'],hardFeasibleGeometry=b.get('geometryOK'),curvatureReductionPercent=100*(1-d['maxTurn']/a['maxTurn']),p95ReductionPercent=100*(1-d['p95Turn']/a['p95Turn']),RMSRatio=d['displacementRMS']/a['displacementRMS']))
 out=dict(protocolSHA256=hashlib.sha256((ROOT/'PROTOCOL.md').read_bytes()).hexdigest(),sourceSHA256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),numpy=np.__version__,params=dict(N=N,around=AROUND,lambda_=LAMBDA,separation=SEP,slope=SLOPE),results=results,decision=decision,passAll=all(x.get('pass_case',x.get('negative',False)) for x in decision))
 (ROOT/'result.json').write_text(json.dumps(out,indent=1,allow_nan=False));print('DECISION',json.dumps(decision),flush=True)
if __name__=='__main__':main()
