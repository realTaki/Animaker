"""One frozen structural repair: exact XY overlapping facet support, LP minimal
depth scalar knots, true reverse-quarter Mixer output. No new style parameters."""
import os,json,hashlib,sys
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
from scipy.spatial import cKDTree
D=Path(__file__).resolve().parent;S=D.parent;sys.path.insert(0,str(S))
from glb_io import GLB
ROOT=Path(os.environ['E4_REPO'])
sys.path.insert(0,str(ROOT/'base/qa'))
from strict_crossing_gate import exact,cross_exact
BASE=Path(os.environ['E4_BASE_GLB'])
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,d):p.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
g=GLB(BASE);F=json.loads((S/'fit-receipt.json').read_text());arms=['generic','personal'];B=[GLB(S/f'{a}.glb') for a in arms]
assert all(sha(S/f'{a}.glb')==F['arms'][a]['sha256'] for a in arms)
assert F['quarterKnots']==[.25,.5,.75,1.]
NODES=[57,56];MAX=.00055;MARGIN=.00020;CLEAR=.00005;Q=np.linspace(0,1,17)
def norm(a):return a/np.maximum(np.linalg.norm(a,axis=-1,keepdims=True),1e-20)
def normals(v,f):
 t=v[f];n=np.zeros_like(v);q=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0])
 for k in range(3):np.add.at(n,f[:,k],q)
 return norm(n)
def cross2(a,b):return a[...,0]*b[...,1]-a[...,1]*b[...,0]
def bary(tri,xy):
 a=tri[:,0,:2];u=tri[:,1,:2]-a;v=tri[:,2,:2]-a;d=cross2(u,v)
 p=xy-a[:,None,:];ok=np.abs(d)>1e-16
 b=np.divide(cross2(p,v[:,None]),d[:,None],out=np.full(p.shape[:2],np.nan),where=ok[:,None]);c=np.divide(cross2(u[:,None],p),d[:,None],out=np.full(p.shape[:2],np.nan),where=ok[:,None]);return np.stack([1-b-c,b,c],axis=-1)
def make_set(t,labels):
 ctr=t[:,:,:2].mean(1);rad=np.linalg.norm(t[:,:,:2]-ctr[:,None],axis=2).max(1)
 return dict(t=t,labels=labels,ctr=ctr,rad=rad,tree=cKDTree(ctr),lo=t[:,:,:2].min(1),hi=t[:,:,:2].max(1))
all_parts={};Ts=[];L=[]
for i,n in enumerate(g.j['nodes']):
 if i in NODES or 'mesh' not in n:continue
 p=g.world(i);f=g.faces(i);t=p[f];lo=t.min(1);hi=t.max(1)
 sel=((hi>[-.11,1.515,.035])&(lo<[.11,1.60,.15])).all(1);all_parts[i]=(n.get('name',''),p,f,lo,hi)
 if n.get('name') in ['Hair','Temporal_roots']:continue
 if sel.any():
  t0=t[sel];area=np.abs(cross2(t0[:,1,:2]-t0[:,0,:2],t0[:,2,:2]-t0[:,0,:2]))
  Ts.extend(t0[area>1e-16]);L.extend([i]*int((area>1e-16).sum()))
U=np.asarray(Ts);labels=np.asarray(L);host=make_set(U,labels);face=make_set(U[labels==196],labels[labels==196])
print('physical front candidate triangle count',len(U),'face',len(face['t']),flush=True)
def point_depth(xy,S0):
 # Exact frontmost actual planar depth for each point. Only actual face host;
 # no source normal, no estimated depth field. Query each local 2D chart.
 out=[]
 for v in xy:
  ids=np.asarray(S0['tree'].query_ball_point(v,float(S0['rad'].max()+1e-12)),int)
  ids=ids[((S0['lo'][ids]-1e-10<=v)&(S0['hi'][ids]+1e-10>=v)).all(1)]
  tri=S0['t'][ids];w=bary(tri,np.repeat(v[None,None,:],len(tri),axis=0))[:,0,:];ok=(w>=-1e-8).all(1)
  if not ok.any():raise ValueError('escaped actual face support')
  out.append(np.max(np.sum(w[ok]*tri[ok,:,2],axis=1)))
 return np.array(out)
def overlap_gap(p,f,S0):
 A=p[f];ctr=A[:,:,:2].mean(1);rad=np.linalg.norm(A[:,:,:2]-ctr[:,None],axis=2).max(1)
 lo=A[:,:,:2].min(1);hi=A[:,:,:2].max(1);pairs=[]
 for i,ids in enumerate(S0['tree'].query_ball_point(ctr,rad+S0['rad'].max()+1e-12)):
  if not ids:continue
  ids=np.asarray(ids,int);ids=ids[((S0['hi'][ids]>=lo[i]-1e-11)&(S0['lo'][ids]<=hi[i]+1e-11)).all(1)]
  if len(ids):pairs.extend(zip([i]*len(ids),ids.tolist()))
 pairs=np.asarray(pairs,int);assert len(pairs)
 X=A[pairs[:,0]];Y=S0['t'][pairs[:,1]]
 # Vertices contained in opposite triangle plus all 3x3 segment crossings.
 # Extrema of the linear depth difference over convex polygon occur there.
 x=X[:,:,:2];y=Y[:,:,:2];e=np.roll(x,-1,axis=1)-x;d=np.roll(y,-1,axis=1)-y
 dx=y[:,None,:,:]-x[:,:,None,:];E=e[:,:,None,:];V=d[:,None,:,:];de=cross2(E,V)
 t=np.divide(cross2(dx,V),de,out=np.full(de.shape,np.nan),where=np.abs(de)>1e-16);u=np.divide(cross2(dx,E),de,out=np.full(de.shape,np.nan),where=np.abs(de)>1e-16)
 pts=x[:,:,None]+t[...,None]*E;valid=(t>=-1e-8)&(t<=1+1e-8)&(u>=-1e-8)&(u<=1+1e-8)
 P=np.concatenate([x,y,pts.reshape(len(X),9,2)],axis=1)
 wx=bary(X,P);wy=bary(Y,P);ok=(wx>=-1e-7).all(-1)&(wy>=-1e-7).all(-1);ok[:,6:]&=valid.reshape(len(X),9)
 diff=(wx*X[:,None,:,2]-wy*Y[:,None,:,2]).sum(-1);diff=np.where(ok,diff,np.inf)
 ii,jj=np.unravel_index(diff.argmin(),diff.shape);assert np.isfinite(diff[ii,jj])
 return float(diff[ii,jj]),int(S0['labels'][pairs[ii,1]])
def vec(x,e,arm,k):
 i=NODES[e];pr=B[arm].prim(i);p=B[arm].arr(pr['attributes']['POSITION']).astype(float)
 if k>=0:p+=B[arm].arr(pr['targets'][x*4+k]['POSITION']).astype(float)
 v=B[arm].world(i,p);v[:,2]=point_depth(v[:,:2],face)+MARGIN;return v
def IDs(a,x,k):return 1+a*36+x*4+k
solution=[];all_pose=[];LProws=[];initial=[]
for e,i in enumerate(NODES):
 f=g.faces(i);bb=vec(0,e,0,-1)
 K=[bb]+[vec(x,e,a,k) for a in range(2) for x in range(9) for k in range(4)];rows=[];targets=[];meta=[]
 for a in range(2):
  for x in range(9):
   for q in Q:
    seg=min(int(np.ceil(q*4))-1,3);seg=max(seg,0);t=q*4-seg;j0=0 if seg==0 else IDs(a,x,seg-1);j1=IDs(a,x,seg);v=(1-t)*K[j0]+t*K[j1];gap,hostid=overlap_gap(v,f,host);r=np.zeros(len(K));r[j0]+=1-t;r[j1]+=t;rows.append(r);targets.append(max(0,CLEAR-gap));meta.append({'arm':arms[a],'expression':x,'q':float(q),'gapBeforeMm':gap*1000,'bottleneckNode':hostid,'requiredLiftMm':max(0,CLEAR-gap)*1000})
 R=np.array(rows);Y=np.asarray(targets);c=np.ones(len(K));c[0]=2
 opt=linprog(c,A_ub=-R,b_ub=-Y,bounds=[(0,MAX)]*len(K),method='highs')
 if not opt.success:
  uncon=linprog(c,A_ub=-R,b_ub=-Y,bounds=[(0,None)]*len(K),method='highs');lift=uncon.x if uncon.success else np.full(len(K),np.nan)
  solution.append({'eye':e,'feasible':False,'message':opt.message,'unboundedMinimumTotalLiftMaxMm':float(np.max(lift)*1000) if uncon.success else None,'rows':meta});print('eye',e,'infeasible max required',np.max(Y)*1000,'unbounded peak',np.max(lift)*1000,'worst',meta[int(np.argmax(Y))],flush=True);all_pose.append(None);continue
 print('eye',e,'feasible lift maxmm',np.max(opt.x)*1000,'before worst',meta[int(np.argmax(Y))],flush=True)
 # No retune: actual positive LP knot lift and exact same old XY.
 for k,v in enumerate(K):v[:,2]+=opt.x[k]
 solution.append({'eye':e,'feasible':True,'extraKnotLiftMm':(opt.x*1000).tolist(),'minimumConstraintGapAfterMm':float(np.min(R@opt.x-Y)*1000),'rows':meta});all_pose.append(K)
save(D/'clearance-solve.json',{'protocolSHA':sha(D/'protocol.md'),'staticBareSupportTriangleCount':len(U),'faceTriangleCount':len(face['t']),'solutions':solution,'pass':all(x['feasible'] for x in solution)})
if not all(x['feasible'] for x in solution):
 print('Gate failed: no repaired model generated; original arms preserved.',flush=True);raise SystemExit(0)
# If geometry feasible, emit exact standard portable new neutral and targets.
# Same original full motion animations replaced only for appended e4 clips.
# Reverse quarter knots ensure same geometric trajectory return.
out={}
for a,A in enumerate(arms):
 h=GLB(S/f'{A}.glb')
 for e,i in enumerate(NODES):
  pr=h.prim(i);base=h.local(i,all_pose[e][0]);ix=g.faces(i);nr=normals(base,ix);pr['attributes']['POSITION']=h.add(base,'VEC3',34962);pr['attributes']['NORMAL']=h.add(nr,'VEC3',34962)
  for x in range(9):
   for k in range(4):
    p=h.local(i,all_pose[e][IDs(a,x,k)]);q=normals(p,ix)
    pr['targets'][x*4+k]={'POSITION':h.add(p-base,'VEC3',34962),'NORMAL':h.add(q-nr,'VEC3',34962)}
 h.j['animations']=h.j['animations'][:29];times=h.add(np.arange(9,dtype=np.float32)/8,'SCALAR')
 for x,r in enumerate(F['arms'][A]['rows']):
  w=np.zeros((9,36),np.float32)
  for j,k in enumerate([None,0,1,2,3,2,1,0,None]):
   if k is not None:w[j,x*4+k]=1.
  outacc=h.add(w.ravel(),'SCALAR');h.j['animations'].append({'name':'Q4e4_'+r['id'],'samplers':[{'input':times,'output':outacc,'interpolation':'LINEAR'}],'channels':[{'sampler':0,'target':{'node':i,'path':'weights'}}for i in NODES]})
 path=D/f'{A}.glb';h.write(path);r=GLB(path);assert h.j['nodes']==g.j['nodes'] and h.j['materials']==g.j['materials'] and h.j['skins']==g.j['skins'] and h.j['animations'][:29]==g.j['animations'];assert h.b[:g.old]==g.b
 armrows=[]
 for e,i in enumerate(NODES):
  pr=r.prim(i);ix=r.faces(i);orig=g.world(i);p0=r.arr(pr['attributes']['POSITION']).astype(float)
  for x,z in enumerate(F['arms'][A]['rows']):
   old= B[a].prim(i);vold=B[a].arr(old['attributes']['POSITION']).astype(float)
   pts=[p0]+[p0+r.arr(pr['targets'][x*4+k]['POSITION']).astype(float) for k in range(4)]
   opts=[vold]+[vold+B[a].arr(old['targets'][x*4+k]['POSITION']).astype(float) for k in range(4)]
   for q in Q:
    seg=min(max(int(np.ceil(q*4))-1,0),3);t=q*4-seg
    v=r.world(i,(1-t)*pts[seg]+t*pts[seg+1]);ov=B[a].world(i,(1-t)*opts[seg]+t*opts[seg+1])
    gap,bottleneck=overlap_gap(v,ix,host);res=(v[:,2]-point_depth(v[:,:2],face))*1000;sc=exact(v,ix,np.ones(len(ix),bool));tri=v[ix];oldtri=orig[ix];na=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);nb=np.cross(oldtri[:,1]-oldtri[:,0],oldtri[:,2]-oldtri[:,0]);crosses={}
    for j,(name,pp,ff,lo,hi) in all_parts.items():
     sel=((hi>=v.min(0))&(lo<=v.max(0))).all(1)
     if sel.any():
      cross=cross_exact(v,ix,pp,ff,selected_b=sel)
      if len(cross):crosses[name]=len(cross)
    armrows.append({'eye':e,'id':z['id'],'q':float(q),'projectedXYErrorM':float(np.max(np.abs(v[:,:2]-ov[:,:2]))),'clearanceMm':gap*1000,'bottleneckNode':bottleneck,'skinDepthResidualMm':np.percentile(res,[0,50,95,100]).tolist(),'selfPairs':len(sc),'crossPairs':crosses,'degenerate':int((np.linalg.norm(na,axis=1)<1e-16).sum()),'flipProjected':int((na[:,2]*nb[:,2]<=0).sum())})
 out[A]={'sha256':sha(path),'rows':armrows}
 print(A,sha(path),'max residual',max(r['skinDepthResidualMm'][-1] for r in armrows),'minimum actual clearance',min(r['clearanceMm'] for r in armrows),'crosses',sum(bool(r['crossPairs']) for r in armrows),'maxXYm',max(r['projectedXYErrorM'] for r in armrows),flush=True)
save(D/'actual-repaired-audit.json',out)
