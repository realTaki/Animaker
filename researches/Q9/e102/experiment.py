#!/usr/bin/env python3
"""Q9/e102: native CC0 arm annulus matched 192-triangle retopology; source-only neutral freeze then exact native morph transfer."""
import argparse,collections,hashlib,json,math,os,sys,time
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from PIL import Image,ImageDraw
D=Path(__file__).resolve().parent
BASE=D.parents[1]; S=BASE/'cloud-source'
sys.path[:0]=[str(S),str(BASE),str(S/'base/qa')]
from donor_probe import FBX,text,properties,polies
from render_native_subset import Camera,raster,clay
from strict_crossing_gate import exact
SOURCE='6dc8bfd74835e482f625a6a27843d2780a898153fef5a0a51de060bfe476e926'
SEAM=[863,823,841,818,846,832,872,879,871]
KEYS=['LowerArm_Slim','LowerArm_L']
VIEWS=[(0,0),(55,15),(-45,-20),(90,0)]
def hf(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def ah(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def wr(p,x):Path(p).write_text(json.dumps(x,indent=2,sort_keys=True,allow_nan=False)+'\n')
def scalar(x):return float(x)
def load(target=False):
 a=(S/'Akane-PC1.1-author.fbx').read_bytes();assert hashlib.sha256(a).hexdigest()==SOURCE
 f=FBX(a);ob={x.props[0]:x for x in f.tree('Objects').kids if x.props and isinstance(x.props[0],int)};inc=collections.defaultdict(list);out=collections.defaultdict(list)
 for x in f.tree('Connections').kids:
  if x.name=='C' and len(x.props)>=3 and all(isinstance(z,int)for z in x.props[1:3]):inc[x.props[2]].append(x.props[1]);out[x.props[1]].append(x.props[2])
 def kids(i,n,s=None):return [ob[j]for j in inc[i]if j in ob and ob[j].name==n and(s is None or text(ob[j].props[2])==s)]
 m=next(x for x in ob.values()if x.name=='Model'and text(x.props[1])=='SiroinoSotai_PC')
 g=kids(m.props[0],'Geometry','Mesh')[0];p=properties(m);rot=Rotation.from_euler('xyz',p.get('Lcl Rotation',[0,0,0]),degrees=True);sc=np.asarray(p.get('Lcl Scaling',[1,1,1]));P=rot.apply(g.value('Vertices').reshape(-1,3)*sc)+np.asarray(p.get('Lcl Translation',[0,0,0]))
 F=polies(g.value('PolygonVertexIndex'));T=np.asarray([[q[0],q[j],q[j+1]]for q in F for j in range(1,len(q)-1)],int);st=np.r_[0,np.cumsum([len(q)for q in F])[:-1]]
 uv=g.first('LayerElementUV');u=uv.value('UV').reshape(-1,2);ui=uv.value('UVIndex');u=u[ui if ui is not None else np.arange(sum(map(len,F)))];UV=np.asarray([[u[o],u[o+j],u[o+j+1]]for q,o in zip(F,st)for j in range(1,len(q)-1)])
 assert len(P)==8435 and len(T)==16732 and collections.Counter(map(len,F))=={3:16684,4:24}
 mask=(P[T,0].min(1)>=.235)&(P[T,0].max(1)<=.43)&(P[T,1].min(1)>.95)
 ids=np.flatnonzero(mask);vid=np.unique(T[mask]);tf=np.searchsorted(vid,T[mask]);assert len(tf)==290 and len(vid)==157
 fields={};meta={}
 for b in kids(g.props[0],'Deformer','BlendShape'):
  for c in kids(b.props[0],'Deformer','BlendShapeChannel'):
   k=text(c.props[1])
   if k not in KEYS:continue
   s=kids(c.props[0],'Geometry','Shape')[0];ix=s.value('Indexes');w=c.value('FullWeights')
   assert ix is not None and len(np.unique(ix))==len(ix) and bool(np.all(w==100))
   meta[k]={'originalSparseCount':int(len(ix)),'regionSparseCount':int(len(np.intersect1d(ix,vid))),'indexSHA':ah(ix),'fullWeightsSHA':ah(w)}
   if target:
    q=np.zeros_like(P);q[ix]=rot.apply(s.value('Vertices').reshape(-1,3)*sc);assert np.isfinite(q).all();fields[k]=q
 assert [meta[k]['regionSparseCount']for k in KEYS]==[131,102]
 bone=[];names=[];weights=[];bind=[]
 for s in kids(g.props[0],'Deformer','Skin'):
  for c in kids(s.props[0],'Deformer','Cluster'):
   bl=kids(c.props[0],'Model')[0];key=text(bl.props[1]);ix=c.value('Indexes');w=c.value('Weights')
   if ix is None:continue
   v=np.zeros(len(P),float);v[ix]=w;bone.append(bl.props[0]);names.append(key);weights.append(v);bind.append(c.value('TransformLink').reshape(4,4))
 W=np.asarray(weights).T;assert np.isfinite(W).all() and W[vid].min()>=0 and W.sum(axis=1).min()>0
 B=np.asarray(bind);el=names.index('LowerArm_L');root=bone[el];piv=B[el,3,:3]
 # Native model hierarchy, lower-arm rotation is one explicit world-space diagnostic transform.
 desc={root};front=[root]
 while front:
  i=front.pop()
  for j in inc[i]:
   if j not in desc and j in ob and ob[j].name=='Model':desc.add(j);front.append(j)
 affected=np.array([j in desc for j in bone]);assert affected[el] and 'Hand_L' in [n for n,v in zip(names,affected)if v]
 axis=B[el,:3,:3];axis=axis/np.linalg.norm(axis,axis=1)[:,None];axis=axis[np.argmax(abs(axis[:,2]))];axis=axis if axis[2]>0 else -axis
 return dict(P=P,T=T,UV=UV,mask=mask,ids=ids,vid=vid,p=P[vid],t=tf,uv=UV[mask],W=W,w=W[vid],bind=B,bones=names,aff=affected,pivot=piv,axis=axis,meta=meta,fields=fields,source_hash=SOURCE)
def edgemap(t):
 E=collections.defaultdict(list)
 for i,f in enumerate(t):
  for j in range(3):
   a,b=int(f[j]),int(f[(j+1)%3]);E[tuple(sorted((a,b)))].append((i,a,b,j))
 return E
def loops_from_edges(edges):
 L=collections.defaultdict(list)
 for a,b in edges:L[a].append(b);L[b].append(a)
 assert all(len(v)==2 for v in L.values())
 loops=[];todo=set(L)
 while todo:
  s=min(todo);prev=None;cur=s;row=[]
  while cur not in row:
   row.append(cur);todo.remove(cur)
   nb=sorted(L[cur]);n=nb[0]if nb[0]!=prev else nb[1];prev,cur=cur,n
  assert cur==s
  loops.append(row)
 return loops
def ring_order(p,L,i):
 j=L.index(i);L=L[j:]+L[:j];q=p[L,1:];area=np.sum(q[:,0]*np.roll(q[:,1],-1)-np.roll(q[:,0],-1)*q[:,1])
 return L if area>0 else L[:1]+L[:0:-1]
def topo(p,t,uv=None):
 E=edgemap(t);bd=[k for k,v in E.items()if len(v)==1];L=loops_from_edges(bd)
 assert all(len(v)<=2 for v in E.values());assert all(v[0][1]!=v[1][1] for v in E.values()if len(v)==2)
 v=np.unique(t);assert len(v)==len(p);assert len(p)-len(E)+len(t)==0 and len(L)==2
 seams=[]
 if uv is not None:
  for k,v in E.items():
   if len(v)!=2:continue
   vals=[]
   for i,a,b,j in v:
    q=uv[i,[j,(j+1)%3]]
    vals.append(q if a<b else q[::-1])
   if not np.allclose(vals[0],vals[1],rtol=0,atol=1e-8):seams.append(k)
 return E,bd,L,seams
def closest(q,p,t,chunk=90):
 """Exact Euclidean closest point on actual triangles (plane interior or one of three edges)."""
 q=np.asarray(q,float).reshape(-1,3);tri=p[t];A,B,C=tri[:,0],tri[:,1],tri[:,2]
 e=B-A;f=C-A;ee=(e*e).sum(1);ff=(f*f).sum(1);ef=(e*f).sum(1);den=ee*ff-ef**2
 inds=[];weights=[];ds=[]
 for i in range(0,len(q),chunk):
  x=q[i:i+chunk,None,:];ap=x-A;ae=np.einsum('bti,ti->bt',ap,e);af=np.einsum('bti,ti->bt',ap,f)
  u=np.divide(ff*ae-ef*af,den,out=np.zeros_like(ae),where=den>1e-24);v=np.divide(ee*af-ef*ae,den,out=np.zeros_like(ae),where=den>1e-24)
  y=A+u[...,None]*e+v[...,None]*f
  d=((x-y)**2).sum(-1);d[(u<0)|(v<0)|(u+v>1)|(den[None,:]<=1e-24)]=np.inf
  w=np.stack((1-u-v,u,v),axis=-1)
  for j,k in ((0,1),(1,2),(2,0)):
   E=tri[:,k]-tri[:,j];s=np.divide(np.einsum('bti,ti->bt',x-tri[:,j],E),(E*E).sum(1),out=np.zeros_like(d),where=(E*E).sum(1)>1e-22);s=np.clip(s,0,1)
   yy=tri[:,j]+s[...,None]*E;dd=((x-yy)**2).sum(-1);take=dd<d
   ww=np.zeros_like(w);ww[...,j]=1-s;ww[...,k]=s;w[take]=ww[take];d[take]=dd[take]
  k=d.argmin(1);ii=np.arange(len(k));inds.extend(k);weights.extend(w[ii,k]);ds.extend(d[ii,k])
 return np.array(inds,int),np.array(weights),np.sqrt(np.maximum(ds,0))
def bary_interp(x,source_t,m,w):
 vals=x[source_t[m]]
 return np.einsum('ij,ij...->i...',w,vals)
def normal(p,t):return np.cross(p[t[:,1]]-p[t[:,0]],p[t[:,2]]-p[t[:,0]])
def norm(x):return np.linalg.norm(x,axis=-1)
def normunit(x):return x/np.maximum(norm(x),1e-30)[:,None]
def bind(p,t,pin,pinmap,src):
 tri,bary,d=closest(p,src['p'],src['t'])
 for j,s in pinmap.items():
  vi=np.flatnonzero(np.any(src['t']==s,axis=1))[0];tri[j]=vi;bary[j]=[float(a==s)for a in src['t'][vi]]
 pp=bary_interp(src['p'],src['t'],tri,bary);assert np.max(norm(pp-p))<1e-8
 p=pp.copy();return p,tri,bary,d
def qem(src,pins,seam_edges):
 p=src['p'].copy();t=src['t'].copy();orig=src['t'];Q=np.zeros((len(p),4,4));nn=normunit(normal(p,t));planes=np.c_[nn,-np.sum(nn*p[t[:,0]],axis=1)]
 for f,pl in zip(t,planes):Q[f]+=np.outer(pl,pl)
 fixed=set(pins);hist=[]
 for step in range(49):
  em=edgemap(t);nb=collections.defaultdict(set)
  for a,b in em:nb[a].add(b);nb[b].add(a)
  options=[]
  for (a,b),fs in em.items():
   if len(fs)!=2 or (a in fixed and b in fixed):continue
   opp=set(t[fs[0][0]])|set(t[fs[1][0]]);opp-={a,b}
   if nb[a]&nb[b]!=opp:continue
   if b in fixed:a,b=b,a
   q=Q[a]+Q[b]
   if a in fixed:r=p[a]
   else:
    pts=[p[a],p[b],(p[a]+p[b])/2]
    try:
     if np.linalg.cond(q[:3,:3])<1e10:
      v=np.linalg.solve(q[:3,:3],-q[:3,3])
      if norm(v-(p[a]+p[b])/2)<=2.5*norm(p[a]-p[b]):pts.append(v)
    except np.linalg.LinAlgError:pass
    z=np.c_[pts,np.ones(len(pts))];r=np.array(pts)[np.argmin(np.einsum('bi,ij,bj->b',z,q,z))]
   z=np.r_[r,1.];cost=float(z@q@z);options.append((cost,a,b,np.array(r)))
  done=False
  for _,a,b,r in sorted(options,key=lambda z:z[:3]):
   if a not in fixed:
    ix,ww,dd=closest(r,src['p'],src['t']);r=bary_interp(src['p'],src['t'],ix,ww)[0]
   t2=t.copy();t2[t2==b]=a;good=(t2[:,0]!=t2[:,1])&(t2[:,1]!=t2[:,2])&(t2[:,0]!=t2[:,2])
   if good.sum()!=len(t)-2:continue
   cand=t2[good];affected=(t[good]==a).any(1)|(t[good]==b).any(1)
   if len(np.unique(np.sort(cand,axis=1),axis=0))!=len(cand):continue
   newp=p.copy();newp[a]=r
   n0=normal(p,t[good][affected]);n1=normal(newp,cand[affected])
   if norm(n1).min()<1e-10 or np.any(np.sum(n0*n1,axis=1)<=.03*norm(n0)*norm(n1)):continue
   newe=edgemap(cand)
   if not seam_edges<=set(newe) or any(len(v)>2 for v in newe.values()):continue
   p[a]=r;Q[a]+=Q[b];t=cand;hist.append((int(a),int(b)));done=True;break
  if not done:raise RuntimeError(f'QEM unfilled at {len(t)}T; {step} of 49 collapses')
  assert len(t)==290-2*(step+1)
 v=np.unique(t);tt=np.searchsorted(v,t);assert len(v)==108 and len(tt)==192
 pinmap={i:int(s)for i,s in enumerate(v)if s in fixed};return p[v],tt,pinmap,hist
def section_loop(p,t,x,seampos):
 edges=set();pos={}
 for tri in t:
  z=p[tri];d=z[:,0]-x;pts=[]
  for j in range(3):
   k=(j+1)%3
   if abs(d[j])<1e-11:pts.append(z[j])
   if d[j]*d[k]<-1e-21:pts.append(z[j]+(z[k]-z[j])*(d[j]/(d[j]-d[k])))
  rr={}
  for r in pts:rr[tuple(np.round(r,9))]=r
  if len(rr)==2:
   a,b=sorted(rr)
   edges.add((a,b));pos.update(rr)
 L=collections.defaultdict(list)
 for a,b in edges:L[a].append(b);L[b].append(a)
 assert L and all(len(v)==2 for v in L.values())
 st=tuple(np.round(seampos,9));assert st in L
 cur=st;prev=None;row=[]
 while cur not in row:
  row.append(cur);a,b=sorted(L[cur]);n=a if a!=prev else b;prev,cur=cur,n
 assert cur==st and len(row)==len(L)
 q=np.array([pos[r]for r in row]);q[0]=seampos
 area=np.sum(q[:,1]*np.roll(q[:,2],-1)-np.roll(q[:,1],-1)*q[:,2])
 if area<0:q=q[np.r_[0,np.arange(len(q)-1,0,-1)]]
 assert len(q)>=12
 return q
def arc(p):
 z=np.vstack([p,p[0]]);a=np.r_[0,np.cumsum(norm(np.diff(z,axis=0)))];return z,a/a[-1]
def sample12(p):
 z,a=arc(p);q=np.arange(12)/12
 return np.stack([np.interp(q,a,z[:,d])for d in range(3)],axis=1)
def zipper(p,lo,hi):
 _,a=arc(p[lo]);_,b=arc(p[hi]);i=j=0;f=[]
 while i<len(lo) or j<len(hi):
  if j==len(hi) or (i<len(lo) and a[i+1]<=b[j+1]):
   f.append([lo[i%len(lo)],lo[(i+1)%len(lo)],hi[j%len(hi)]]);i+=1
  else:
   f.append([lo[i%len(lo)],hi[(j+1)%len(hi)],hi[j%len(hi)]]);j+=1
 return f
def ring_b(src,L,sv):
 P=src['p'];V=[];rows=[];pinmap={}
 low=min(L,key=lambda q:P[q,0].mean());hi=max(L,key=lambda q:P[q,0].mean())
 for q,anchor in [(low,sv[0]),(hi,sv[-1])]:assert anchor in q
 low=ring_order(P,low,sv[0]);hi=ring_order(P,hi,sv[-1]);assert [len(low),len(hi)]==[11,13]
 def add(q,ids):
  i=len(V);V.extend(q);pinmap.update({i+j:int(v)for j,v in enumerate(ids)if v>=0});return list(range(i,len(V)))
 rows.append(add(P[low],low))
 for s in sv[1:-1]:
  q=sample12(section_loop(P,src['t'],P[s,0],P[s]));q[0]=P[s]
  rows.append(add(q,[s]+[-1]*11))
 rows.append(add(P[hi],hi))
 p=np.array(V)
 f=zipper(p,rows[0],rows[1]);quads=[]
 for a,b in zip(rows[1:-2],rows[2:-1]):
  for i in range(12):
   q=[a[i],a[(i+1)%12],b[(i+1)%12],b[i]];quads.append(q);f.extend([q[:3],[q[0],q[2],q[3]]])
 f.extend(zipper(p,rows[-2],rows[-1]));t=np.array(f,int);qqu=np.array(quads,int)
 assert len(t)==192 and len(p)==108 and len(qqu)==72
 # Match inherited source-oriented native rim exactly; one global reversal if source orientation differs.
 sourceE=edgemap(src['t']);E=edgemap(t);o={s:j for j,s in pinmap.items()}
 same=[]
 for (a,b),x in sourceE.items():
  if len(x)==1:
   A,B=o[a],o[b];r=E[tuple(sorted((A,B)))];assert len(r)==1
   same.append((pinmap[r[0][1]],pinmap[r[0][2]])==(x[0][1],x[0][2]))
 assert all(same) or not any(same)
 if not any(same):t=t[:,[0,2,1]];qqu=qqu[:,[0,3,2,1]]
 return p,t,pinmap,qqu,rows
def uv_assign(src,p,t,tri,bary,pinmap):
 # Neutral triangle material-coordinate map, duplicate true seam corner UV values only for original seam pins.
 u=np.einsum('ij,ijk->ik',bary,src['uv'][tri]);opts=[]
 for i,x in enumerate(u):
  if i not in pinmap:opts.append([x]);continue
  s=pinmap[i];pts=[]
  for fi,j in zip(*np.where(src['t']==s)):
   q=src['uv'][fi,j]
   if not any(np.max(abs(q-y))<1e-9 for y in pts):pts.append(q.copy())
  opts.append(pts)
 import itertools
 uv=np.asarray([min(itertools.product(*(opts[j]for j in f)),key=lambda x:sum(float(np.sum((x[j]-x[(j+1)%3])**2))for j in range(3)))for f in t])
 return uv
def q95(x):return float(np.quantile(x,.95))
def shape_data(src,p,t,pinmap,sv):
 p,m,b,d=bind(p,t,None,pinmap,src)
 uv=uv_assign(src,p,t,m,b,pinmap);W=bary_interp(src['w'],src['t'],m,b);W=np.maximum(W,0)
 E,bd,L,seams=topo(p,t,uv);pinrev={s:i for i,s in pinmap.items()};expected={tuple(sorted((pinrev[a],pinrev[b])))for a,b in zip(sv,sv[1:])}
 srcE=edgemap(src['t']);boundary_exact=True
 for (a,b),rows in srcE.items():
  if len(rows)!=1:continue
  x=E.get(tuple(sorted((pinrev[a],pinrev[b]))),[])
  if len(x)!=1:boundary_exact=False;continue
  i,aa,bb,j=x[0];ri,A,B,k=rows[0]
  q=uv[i,[j,(j+1)%3]];r=src['uv'][ri,[k,(k+1)%3]]
  boundary_exact&=bool(np.array_equal(q,r)if (pinmap[aa],pinmap[bb])==(A,B)else np.array_equal(q,r[::-1]))
 for i,s in pinmap.items():assert np.array_equal(p[i],src['p'][s]) and np.array_equal(W[i],src['w'][s])
 j,ww,dd=closest(src['p'],p,t);cen=closest(p[t].mean(1),src['p'],src['t'])[0]
 # Source chart UV orientation per candidate face, compared against matching source triangle.
 def signed(u):return np.cross(u[:,1]-u[:,0],u[:,2]-u[:,0])
 us=signed(uv);ut=signed(src['uv'][cen])
 return dict(P=p,T=t,M=m,B=b,UV=uv,W=W,orig=np.array([pinmap.get(i,-1)for i in range(len(p))]),J=j,K=ww,C=cen,
   uvSeamExact=set(seams)==expected,uvBoundaryExact=bool(boundary_exact),
   uvNegativeRelative=int(np.sum(us*ut<0)),uvDegenerate=int(np.sum(abs(us)<1e-14)),seamCount=len(seams),pinCount=len(pinmap),
   meshTopology={'euler':len(p)-len(E)+len(t),'rimSizes':sorted(map(len,L))})
def freeze(src):
 E,bd,L,seams=topo(src['p'],src['t'],src['uv']);sv=np.searchsorted(src['vid'],SEAM);assert np.array_equal(src['vid'][sv],SEAM)
 assert set(seams)=={tuple(sorted((a,b)))for a,b in zip(sv,sv[1:])}
 pins=set(np.array(bd).ravel())|set(sv);assert len(pins)==31 and sorted(map(len,L))==[11,13]
 v,t,pinmap,h=qem(src,pins,set(seams));A=shape_data(src,v,t,pinmap,sv)
 v,t,pinmap,qqu,rows=ring_b(src,L,sv);B=shape_data(src,v,t,pinmap,sv)
 B['quads']=qqu;B['rows']=np.array([len(q)for q in rows])
 # Reconstruct the persisted render triangle list from authoring polygons to prove equal array and label-only removal.
 # The actual T retain fixed fan and oriented transition triangles; verify all 144 quad-derived triangles occur once.
 def cyclic(f):return min(tuple(f[i:]+f[:i])for i in range(3))
 fset=collections.Counter(cyclic(list(f))for f in B['T'])
 candidates=[]
 for q in qqu:
  f0=cyclic([int(q[0]),int(q[1]),int(q[2])]);f1=cyclic([int(q[0]),int(q[2]),int(q[3])])
  # If source global flip changed the fan diagonal representation, using reversed original shared diagonal is still exact.
  assert fset[f0]>0 and fset[f1]>0,(q,f0,f1)
  candidates.extend([f0,f1])
 assert len(set(candidates))==144
 arrays={}
 meta={}
 for k,X in [('A',A),('B',B)]:
  for n,v in X.items():
   if isinstance(v,np.ndarray):arrays[k+'_'+n]=v
  meta[k]={n:v for n,v in X.items()if not isinstance(v,np.ndarray)}
  meta[k]['arraySHA']={n:ah(v)for n,v in X.items()if isinstance(v,np.ndarray)}
  meta[k]['V']=len(X['P']);meta[k]['T']=len(X['T'])
 np.savez_compressed(D/'candidate-neutral-private.npz',**arrays)
 rec={'source':{k:ah(src[k])for k in ('P','T','UV','W','vid','ids','bind')},'A':meta['A'],'B':meta['B'],'A_collapseCount':len(h),'B_quadCount':len(qqu),'B_transitionTriangles':48,'B_label_only_TRI_I_exact':True,'privateCandidateSHA':hf(D/'candidate-neutral-private.npz'),'decodedTargetFieldsBeforeFreeze':len(src['fields']),'sourceKeyMeta':src['meta'],'nativeBoneNames':src['bones'],'nativeElbowPivotM':src['pivot'].tolist(),'nativeElbowAxis':src['axis'].tolist(),'rotatedNativeBoneNames':[n for n,a in zip(src['bones'],src['aff'])if a]}
 wr(D/'candidate-freeze.json',rec);print('NEUTRAL FROZEN',hf(D/'candidate-freeze.json'),flush=True)
def load_candidates():
 rec=json.load((D/'candidate-freeze.json').open());assert rec['decodedTargetFieldsBeforeFreeze']==0 and hf(D/'candidate-neutral-private.npz')==rec['privateCandidateSHA']
 q=np.load(D/'candidate-neutral-private.npz');out={}
 for key in ('A','B'):
  x={k.removeprefix(key+'_'):q[k]for k in q.files if k.startswith(key+'_')}
  assert all(ah(v)==rec[key]['arraySHA'][k]for k,v in x.items())
  x.update({k:v for k,v in rec[key].items()if k not in ('arraySHA','V','T')});out[key]=x
 return rec,out
def pose(p,W,s,deg):
 w=W[:,s['aff']].sum(1)/W.sum(1)
 r=Rotation.from_rotvec(np.radians(deg)*s['axis'])
 return p+(r.apply(p-s['pivot'])+s['pivot']-p)*w[:,None]
def volume(p,t):
 E=edgemap(t);loops=loops_from_edges([k for k,l in E.items()if len(l)==1])
 tris=list(p[t])
 for L in loops:
  c=p[L].mean(0)
  for i,a in enumerate(L):
   b=L[(i+1)%len(L)];k=E[tuple(sorted((a,b)))][0]
   tris.append([p[k[2]],p[k[1]],c])
 q=np.asarray(tris);q=q-p.mean(0)
 return abs(float(np.einsum('ij,ij->i',q[:,0],np.cross(q[:,1],q[:,2])).sum()/6))
QUAD=np.asarray([[1/3]*3,[.7,.15,.15],[.15,.7,.15],[.15,.15,.7],[.5,.25,.25],[.25,.5,.25],[.25,.25,.5]])
def samples(p,t):
 n=normal(p,t);s=np.einsum('kj,tji->tki',QUAD,p[t]).reshape(-1,3);w=np.repeat(norm(n),len(QUAD));return s,w
def wrms(x,w):return float(np.sqrt(np.average(x*x,weights=w)))
def wp95(x,w):
 i=np.argsort(x);return float(x[i[np.searchsorted(np.cumsum(w[i]),.95*w.sum())]])
def surface(a,at,b,bt):
 x,w=samples(a,at);d=closest(x,b,bt)[2];y,z=samples(b,bt);e=closest(y,a,at)[2]
 return {'symmetricRMSmm':1000*math.sqrt((wrms(d,w)**2+wrms(e,z)**2)/2),'sourceToCandidateP95mm':1000*wp95(d,w),'candidateToSourceP95mm':1000*wp95(e,z)}
def contact(fullp,fullt,n):
 c=exact(fullp,fullt,np.arange(len(fullt))<n)
 return {'self':int(np.sum(c[:,1]<n)),'context':int(np.sum(c[:,1]>=n)),'outsideFaceRows':sorted(set(int(j-n)for i,j in c if j>=n))}
def make_full(src,fullp,candp,cand):
 outside=src['T'][~src['mask']]
 # Exact shared native pin vertices; unchanged original outside mesh and rest/morph/pose positions.
 mp=np.empty(len(candp),int);new=[]
 for i,s in enumerate(cand['orig']):
  if s>=0:mp[i]=src['vid'][s];assert norm(candp[i]-fullp[mp[i]])<2e-10
  else:mp[i]=len(fullp)+len(new);new.append(candp[i])
 pp=np.vstack([fullp,np.array(new)])
 return pp,np.vstack([mp[cand['T']],outside])
def sec_measure(p,t,x,pin):
 try:
  q=section_loop(p,t,x,pin)
  y=q[:,1:];area=abs(float(np.sum(y[:,0]*np.roll(y[:,1],-1)-np.roll(y[:,0],-1)*y[:,1])/2))
  return dict(status='qualified',widthYmm=float(np.ptp(y[:,0])*1000),depthZmm=float(np.ptp(y[:,1])*1000),areaMM2=area*1e6)
 except (AssertionError,KeyError,ValueError):return dict(status='abstain: source or candidate actual section not a single qualifying loop')
def camera_metric(p,t,q,f,c):
 a,_,z=raster(c(p),t,c.size);b,_,zz=raster(c(q),f,c.size)
 sa=a>=0;sb=b>=0;both=sa&sb;union=sa|sb
 return {'IoU':float(both.sum()/union.sum()) if union.any() else 0.,'depthMAEmm':float(np.abs(z[both]-zz[both]).mean()*1000)if both.any()else 1e9}
def wire_image(p,t,cam,quad_edges=None):
 h,_,z=raster(cam(p),t,cam.size);im=Image.fromarray(clay(p,t,h,cam));d=ImageDraw.Draw(im)
 xyz=cam(p);q=t
 n=normal(p,t);front=(n@cam.axes[2])>0
 e=set(tuple(sorted((int(a),int(b))))for f in q[front]for a,b in zip(f,np.roll(f,-1)))
 if quad_edges is not None:e=e&quad_edges
 for a,b in e:
  # Draw only midpoint-visible edges; do not draw opaque rear through skin.
  mid=(xyz[a]+xyz[b])/2;X,Y=np.round(mid[:2]).astype(int)
  if 0<=X<cam.size[1] and 0<=Y<cam.size[0] and (not np.isfinite(z[Y,X])or mid[2]>=z[Y,X]-.001):
   d.line([tuple(xyz[a,:2]),tuple(xyz[b,:2])],fill=(60,60,66),width=1)
 return im
def evaluate():
 rec,C=load_candidates();src=load(True)
 assert all(ah(src[k])==rec['source'][k]for k in rec['source'])
 outside=src['T'][~src['mask']];vid=src['vid'];S=src['p'];T=src['t'];interior=np.ones(len(S),bool)
 interior[np.searchsorted(vid,SEAM)]=False
 _,bd,_,_=topo(S,T);interior[np.array(bd).ravel()]=False
 Q={k:dict(X)for k,X in C.items()}
 for k,X in Q.items():
  X['restSourceAtMaterialMap']=bary_interp(X['P'],X['T'],X['J'],X['K'])
  X['N0']=normal(X['P'],X['T']);X['edges']=np.array(list(edgemap(X['T'])))
  X['edgeLen0']=norm(X['P'][X['edges'][:,0]]-X['P'][X['edges'][:,1]])
 states=[];boards={};src_n0=normal(S,T);src_e=np.array(list(edgemap(T)));src_edge0=norm(S[src_e[:,0]]-S[src_e[:,1]])
 for key in ['neutral']+KEYS:
  sd=src['fields'].get(key,np.zeros_like(src['P']));full0=src['P']+sd
  dmetrics={'sourceNativeActiveRegionV':int((norm(sd[vid])>1e-8).sum()),'sourceNativeMaxDeltaMM':float(norm(sd[vid]).max()*1000)}
  if key!='neutral':assert dmetrics['sourceNativeActiveRegionV']>=60
  for angle in (0,45,90):
   fullp=pose(full0,src['W'],src,angle);sp=fullp[vid]
   st={'shape':key,'poseDeg':angle,'sourceField':dmetrics,'sourceContact':contact(fullp,np.vstack([src['T'][src['mask']],outside]),len(T)),'sourceVolumeM3':volume(sp,T),'sourceEdgeStretchP95':q95(abs(norm(sp[src_e[:,0]]-sp[src_e[:,1]])/src_edge0-1))}
   center=sp.mean(0);cam=[Camera(center,.27,yaw=y,pitch=p,size=(300,400))for y,p in VIEWS]
   for k,X in Q.items():
    d=bary_interp(sd[vid],T,X['M'],X['B'])
    cp=pose(X['P']+d,X['W'],src,angle);xy=X['T'];mat=bary_interp(cp,xy,X['J'],X['K']);err=mat-sp-(X['restSourceAtMaterialMap']-S)
    rr=surface(sp,T,cp,xy);rr['deformationOnlyMaterialRMSmm']=float(1000*np.sqrt(np.mean(norm(err[interior])**2)))
    rr['materialCoordinateRMSmm']=float(1000*np.sqrt(np.mean(norm((mat-sp)[interior])**2)))
    rr['views']=[camera_metric(sp,T,cp,xy,c)for c in cam]
    pp,ff=make_full(src,fullp,cp,X);cc=contact(pp,ff,len(xy));rr['contact']=cc
    rr['newOutsideFaceRows']=sorted(set(cc['outsideFaceRows'])-set(st['sourceContact']['outsideFaceRows']))
    rr['relativeVolumeAbsError']=abs(volume(cp,xy)/st['sourceVolumeM3']-1)
    if angle==0:
     ss=[]
     for svid in SEAM[1:-1]:
      sv=int(np.searchsorted(vid,svid));ci=int(np.flatnonzero(X['orig']==sv)[0])
      spoint=sp[sv];cpoint=cp[ci];assert norm(spoint-cpoint)<2e-10
      ss.append({'seamSourceId':svid,'actualSectionXmm':float(spoint[0]*1000),'source':sec_measure(sp,T,spoint[0],spoint),'candidate':sec_measure(cp,xy,cpoint[0],cpoint)})
     rr['heldActualSectionMeasurements']=ss
    rr['edgeStretchP95']=q95(abs(norm(cp[X['edges'][:,0]]-cp[X['edges'][:,1]])/X['edgeLen0']-1))
    n=normal(cp,xy);ns=normal(sp,T)[X['C']];rr['degenerateFaces']=int(np.sum(norm(n)<1e-10));rr['oppositeLocalSourceFacet']=int(np.sum(np.sum(n*ns,axis=1)<=0))
    rr['minimumFaceAreaMM2']=float(norm(n).min()*.5*1e6)
    st[k]=rr
    if (key,angle) in [('neutral',0),(KEYS[0],45),(KEYS[1],90)]:boards[(key,angle,k)]=(cp,xy,cam[1])
    if k=='B':
     # Identical ordered render triangles/p/W/UV, with quad authoring label removed, is mathematically identical.
     assert np.array_equal(cp,pose(np.array(X['P']+d,copy=True),np.array(X['W'],copy=True),src,angle))
   if (key,angle) in [('neutral',0),(KEYS[0],45),(KEYS[1],90)]:boards[(key,angle,'source')]=(sp,T,cam[1])
   states.append(st);print('held',key,angle,st['A']['symmetricRMSmm'],st['B']['symmetricRMSmm'],flush=True)
 def absgates(k):
  x=C[k];ss=[v[k]for v in states];held=ss[1:]
  return {'matchedBudgetTopology':bool(len(x['P'])==108 and len(x['T'])==192 and x['meshTopology']['euler']==0 and x['meshTopology']['rimSizes']==[11,13] and x['pinCount']==31),
   'nativeUVSeamAndRim':bool(x['uvSeamExact'] and x['uvBoundaryExact'] and x['uvDegenerate']==0 and x['uvNegativeRelative']==0),
   'nativeNeutralRMSThreshold':ss[0]['symmetricRMSmm']<=1.5,
   'heldAllShapePoseRMS':all(v['symmetricRMSmm']<=2.5 for v in held),
   'heldAllMaterialDeformationRMS':all(v['deformationOnlyMaterialRMSmm']<=1.5 for v in held),
   'heldAllViewMeanIoUandDepth':all(np.mean([w['IoU']for w in v['views']])>=.97 and np.mean([w['depthMAEmm']for w in v['views']])<=2.5 for v in ss),
   'sourceRelativeContact':all(v[k]['contact']['self']<=v['sourceContact']['self'] and v[k]['contact']['context']<=v['sourceContact']['context'] and not v[k]['newOutsideFaceRows']for v in states),
   'nativeFacetOrientation':all(v['degenerateFaces']==0 and v['oppositeLocalSourceFacet']==0 for v in ss),
   'nativeVolumeRelative':all(v['relativeVolumeAbsError']<=.08 for v in ss)}
 absA=absgates('A');absB=absgates('B')
 held=[s for s in states if s['shape']!='neutral' or s['poseDeg']!=0]
 means={k:{'shapeOnlySymmetricRMSmm':float(np.mean([s[k]['symmetricRMSmm'] for s in held if s['poseDeg']==0])),'poseOnlyNeutralSymmetricRMSmm':float(np.mean([s[k]['symmetricRMSmm'] for s in held if s['shape']=='neutral'])),'shapePlusPoseSymmetricRMSmm':float(np.mean([s[k]['symmetricRMSmm'] for s in held if s['shape']!='neutral' and s['poseDeg']!=0])),'heldSymmetricRMSmm':float(np.mean([s[k]['symmetricRMSmm']for s in held])),'heldDeformationOnlyRMSmm':float(np.mean([s[k]['deformationOnlyMaterialRMSmm']for s in held])),'maxNewOutsideFaceRows':max(len(s[k]['newOutsideFaceRows'])for s in states),'maxSelfCrossings':max(s[k]['contact']['self']for s in states),'maxVolumeRelativeAbsError':max(s[k]['relativeVolumeAbsError']for s in states)}for k in Q}
 comp={'bothAbsolutePass':all(absA.values())and all(absB.values()),'BAtLeast10PctSurfaceGain':means['B']['heldSymmetricRMSmm']<=.9*means['A']['heldSymmetricRMSmm'],'BMaterialDeformNoninferior':means['B']['heldDeformationOnlyRMSmm']<=means['A']['heldDeformationOnlyRMSmm']+.1,
 'BContactNoninferior':all(s['B']['contact']['self']<=s['A']['contact']['self']and s['B']['contact']['context']<=s['A']['contact']['context']and set(s['B']['newOutsideFaceRows'])<=set(s['A']['newOutsideFaceRows'])for s in states)}
 # Actual one compact board from same saved mathematical LBS states, not speculative illustration.
 im=Image.new('RGB',(1200,970),(255,255,255));d=ImageDraw.Draw(im)
 for j,name in enumerate(('source','A','B')):d.text((j*400+12,7),{'source':'Native source: 290T','A':'A QEM: 192T','B':'B section-ring quads: 192T'}[name],fill=(8,8,8))
 for i,(key,angle) in enumerate([('neutral',0),(KEYS[0],45),(KEYS[1],90)]):
  for j,k in enumerate(('source','A','B')):
   pp,tt,cam=boards[(key,angle,k)]
   qe=None
   if k=='B' and i==0:qe=set(edgemap(tt))-{tuple(sorted((int(q[0]),int(q[2]))))for q in C['B']['quads']}
   img=wire_image(pp,tt,cam,qe) if i==0 else Image.fromarray(clay(pp,tt,raster(cam(pp),tt,cam.size)[0],cam))
   im.paste(img,(j*400,i*310+24))
   d.text((j*400+7,i*310+31),f'{key}, {angle} deg',fill=(10,10,10))
 im.save(D/'actual-held-board.jpg',quality=92)
 def flow(p,t,quad=None):
  e=set(edgemap(t))
  if quad is not None:e-={tuple(sorted((int(q[0]),int(q[2]))))for q in quad}
  e=np.asarray(sorted(e));v=p[e[:,1]]-p[e[:,0]];a=abs(v[:,0])/np.maximum(norm(v),1e-30)
  return {'authoringEdgeCount':len(e),'axialOrCircumferentialWithin15degFraction':float(np.mean((a>=np.cos(np.deg2rad(15)))|(a<=np.sin(np.deg2rad(15)))))}
 result={'edgeFlowDescriptive':{'source':flow(S,T),'A':flow(C['A']['P'],C['A']['T']),'B':flow(C['B']['P'],C['B']['T'],C['B']['quads'])},'sourceSHA':src['source_hash'],'freezeSHA':hf(D/'candidate-freeze.json'),'modelInputNativeAuthoredFieldsReadAfterFreeze':KEYS,'actualStates':states,'meanHeld':means,'absolute':{'A':absA,'B':absB},'comparative':comp,'strictBAdoption':all(comp.values()),'boardSHA':hf(D/'actual-held-board.jpg'),'scope':'Source-dependent actual author field transfer after neutral topology freeze; candidate mesh is not same source topology; identical binding and diagnostic native LBS. No claim quad labels change LBS or full-role/art quality.'}
 wr(D/'result.json',result)
 print(json.dumps({'absolute':result['absolute'],'means':means,'comparative':comp,'strictBAdoption':result['strictBAdoption']},indent=2),flush=True)
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['neutral','held']);args=ap.parse_args()
 t0=time.monotonic()
 if args.stage=='neutral':
  assert not (D/'candidate-freeze.json').exists();freeze(load(False))
 else:
  assert not (D/'result.json').exists();evaluate()
 print('stage seconds',time.monotonic()-t0,flush=True)

