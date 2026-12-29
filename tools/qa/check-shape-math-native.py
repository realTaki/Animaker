"""External CC0 GirlA source, fixed native graph-derived observations.
No source coordinates or raw assets are written by this harness. Output is solely
aggregate JSON and a raster plot. It checks renderer-free formulas on actual
source samples, NOT recovery from images or scientific method superiority.
"""
import argparse,hashlib,json,sys,subprocess,collections
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from scipy.interpolate import BSpline
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

EXPECTED='3e8227dc015855987713dda4cac03ef842a403b700d86ac8c3cedd13738a24f2'
HERE=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def union(n,pairs):
 u=np.arange(n)
 def find(x):
  while x!=u[x]:u[x]=u[u[x]];x=u[x]
  return x
 for a,b in pairs:
  i,j=find(a),find(b)
  if i!=j:u[j]=i
 return np.array([find(i)for i in range(n)])
def edge_table(F):
 tab=collections.defaultdict(list)
 for i,f in enumerate(F):
  for a,b in zip(f,np.roll(f,-1)):tab[tuple(sorted((int(a),int(b))))].append(i)
 return tab
def edge_groups(F):
 tab=edge_table(F)
 U=union(len(F),((q[0],x)for q in tab.values() for x in q[1:]))
 return [np.flatnonzero(U==i)for i in np.unique(U)]
def weld(P,F):
 u=union(len(P),cKDTree(P).query_pairs(1e-7,output_type='ndarray'))
 rep,W=np.unique(u,return_inverse=True)
 return P[rep],W[F]
def vertex_groups(F,n):
 U=union(n,np.concatenate([F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]]))[F[:,0]]
 return [np.flatnonzero(U==i)for i in np.unique(U)]
def cycle(adj,members):
 A=set(members);s=min(A);nxt=sorted(adj[s]&A)
 assert all(len(adj[i]&A)==2 for i in A)
 out=[s,nxt[0]]
 while len(out)<len(A):
  x=next(iter((adj[out[-1]]&A)-{out[-2]}))
  assert x not in out;out.append(x)
 assert out[0] in adj[out[-1]]
 return out
def fit_clamped(y,t,train,n):
 # Same open clamped degree-3 knots as the JS helper. Fit only exposed rows,
 # endpoints fixed; independent SciPy design + NumPy least squares.
 p=3; knots=np.r_[np.zeros(4),np.arange(1,n-p)/(n-p),np.ones(4)]
 B=BSpline.design_matrix(t[train],knots,p).toarray()
 z=np.asarray(y)[train];f=np.zeros((n,z.shape[1]))
 f[0]=z[0];f[-1]=z[-1]
 f[1:-1],_,rank,_=np.linalg.lstsq(B[:,1:-1],z-B[:,0:1]*f[0]-B[:,-1:]*f[-1],rcond=None)
 assert rank==n-2
 return f,knots
def stats(d):
 d=np.asarray(d)*1000
 return {'n':int(d.size),'rms_mm':float(np.sqrt(np.mean(d*d))),'p95_mm':float(np.percentile(d,95)),'max_mm':float(d.max())}
def independent_basis():
 # Analytic numerical parity (not real source fit): 2124 fixed degree 0..5
 # open-clamped and non-clamped, irregular knot/domain boundary queries.
 g=np.random.default_rng(623);case=[];expected=[]
 for p in range(6):
  for n in range(p+1,p+7):
   for mode in (0,1):
    K=np.sort(g.random(n+p+1)) if mode else np.r_[np.zeros(p+1),np.sort(g.random(n-p-1)),np.ones(p+1)]
    for t in np.r_[K[p],np.linspace(K[p],K[n],23),K[n],K[p:n+1]]:
     case.append([n,p,t,K.tolist()]);expected.append(BSpline.design_matrix([t],K,p).toarray()[0].tolist())
 module=(HERE/'../../base/model/curve-math.mjs').resolve().as_uri()
 js="import fs from 'node:fs';import{splineBasis}from "+json.dumps(module)+";const a=JSON.parse(fs.readFileSync(0,'utf8'));console.log(JSON.stringify(a.map(q=>splineBasis(...q))));"
 got=json.loads(subprocess.check_output(['node','--input-type=module','-e',js],input=json.dumps(case),text=True))
 err=float(max(np.max(np.abs(np.array(a)-b))for a,b in zip(got,expected)));assert len(case)==2124 and err<1e-12
 return {'rows':len(case),'max_abs':err,'scope':'Analytic basis parity to SciPy, not source accuracy'}
def run():
 p=argparse.ArgumentParser();p.add_argument('--repo',required=True,type=Path);p.add_argument('--girl-vrm',required=True,type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args()
 a.repo=a.repo.resolve();a.girl_vrm=a.girl_vrm.resolve()
 assert sha(a.girl_vrm)==EXPECTED,'Wrong actual source bytes'
 sys.path.insert(0,str(a.repo/'base/qa'));from posed_glb import PosedGLB
 parts={q.name:q for q in PosedGLB(a.girl_vrm).parts()}
 # Hair chart: unique native raw-edge island 862T in other/3, known from Q3/e13.
 h=parts['other/3'];selected=[q for q in edge_groups(h.triangles) if len(q)==862];assert len(selected)==1
 HF=h.triangles[selected[0]];E=edge_table(HF);adj=collections.defaultdict(set)
 for (u,v),f in E.items():
  if len(f)==1:adj[u].add(v);adj[v].add(u)
 assert len(adj)==192;loop=cycle(adj,adj)
 # Deterministic first 49 successive vertices on raw chart boundary.
 # Topological ordering/selection, not fitted to held shape or silhouette.
 hi=np.asarray(loop[:49]);hair=h.points[hi];assert len(np.unique(hair,axis=0))==49
 ht=np.arange(49)/48;htrain=np.arange(0,49,2);hh=np.arange(1,49,2)
 hc,hk=fit_clamped(hair,ht,htrain,8)
 # Real tail appendage: unique 320T position-connected component in kemomimi/0.
 k=parts['kemomimi/0'];used=np.unique(k.triangles);mp=np.full(len(k.points),-1);mp[used]=np.arange(len(used))
 P,F=weld(k.points[used],mp[k.triangles]);sel=[g for g in vertex_groups(F,len(P)) if len(g)==320];assert len(sel)==1
 TF=F[sel[0]];edges=edge_table(TF);adj=collections.defaultdict(set)
 for u,v in edges:adj[u].add(v);adj[v].add(u)
 assert len(adj)==162 and all(len(q)==2 for q in edges.values())
 poles=[v for v in adj if len(adj[v])==10];assert len(poles)==2
 root=max(poles,key=lambda i:P[i,1]);L=[[root]];seen={root}
 while True:
  nxt=set().union(*(adj[x]for x in L[-1]))-seen
  if not nxt:break
  L.append(sorted(nxt));seen|=nxt
 assert list(map(len,L))==[1]+[10]*16+[1]
 centers=np.asarray([P[r].mean(0)for r in L]);radius=np.asarray([np.linalg.norm(P[r]-centers[i],axis=1).mean()for i,r in enumerate(L)])[:,None]
 tt=np.arange(18)/17;ttrain=np.r_[np.arange(0,18,2),17];th=np.arange(1,17,2)
 tc,tk=fit_clamped(centers,tt,ttrain,6);rc,rk=fit_clamped(radius,tt,ttrain,6)
 # Root width comes from known train ring 2 only (first sorted native vertex);
 # the withheld ring 1 does not set phase.
 root_width=P[L[2][0]]-centers[2]
 # Genuine native quad-like tail grid: topology-only row orientation/rotation.
 # 10 cross-links and 20 actual triangles required between every consecutive row.
 order=[cycle(adj,L[1])];fsets={frozenset(f)for f in TF}
 def score(prev,x):
  b=sum(x[i] in adj[prev[i]] for i in range(10));q=0
  for i in range(10):
   j=(i+1)%10
   q+=sum(frozenset(t) in fsets for t in ([prev[i],prev[j],x[i]],[prev[j],x[i],x[j]],[prev[i],prev[j],x[j]],[prev[i],x[i],x[j]]))
  return b,q
 for R in L[2:-1]:
  r=cycle(adj,R);cand=[x[i:]+x[:i]for x in (r,list(reversed(r))) for i in range(10)]
  prev=order[-1];best=sorted(cand,key=lambda x:(-score(prev,x)[0],-score(prev,x)[1],x))[0]
  assert score(prev,best)==(10,20)
  order.append(best)
 # Fixed contiguous, non-wrapped chart: native rings 4..10, sectors 0..4.
 ids=np.asarray(order[3:10])[:,:5];actual=P[ids];n,m=ids.shape
 cellfaces=0
 for j in range(n-1):
  for i in range(m-1):
   a0,b,c,d=ids[j,i],ids[j,i+1],ids[j+1,i],ids[j+1,i+1]
   cellfaces+=sum(frozenset(t) in fsets for t in ([a0,b,c],[b,c,d],[a0,b,d],[a0,c,d]))
 assert cellfaces==2*(n-1)*(m-1)==48
 # JS receives only fitted TRAIN controls, parameters, and four physical chart
 # boundaries; never the held curve/center/radius/interior positions.
 inp={'hair':{'controls':hc.tolist(),'t':ht.tolist()},'tail':{'controls':tc.tolist(),'radius':rc.tolist(),'rootWidth':root_width.tolist(),'t':tt.tolist()},'patch':{'bottom':actual[0].tolist(),'top':actual[-1].tolist(),'left':actual[:,0].tolist(),'right':actual[:,-1].tolist()}}
 obj=json.loads(subprocess.check_output(['node',str(HERE/'shape-math-native-run.mjs')],input=json.dumps(inp),text=True))
 hp=np.asarray(obj['curve']);basis=np.asarray(obj['basis'])
 ref=BSpline.design_matrix(ht,hk,3).toarray();basis_err=float(np.max(np.abs(basis-ref)));assert basis_err<2e-14
 assert np.max(np.abs(hp-ref@hc))<1e-11
 cp=np.asarray(obj['centers']);rp=np.asarray(obj['radii'])
 assert np.max(np.abs(cp-BSpline.design_matrix(tt,tk,3).toarray()@tc))<1e-11
 assert np.max(np.abs(rp-(BSpline.design_matrix(tt,rk,3).toarray()@rc)[:,0]))<1e-11
 frames=obj['frames'];M=np.array([[f['width'],f['depth'],f['tangent']]for f in frames]);orth=float(np.max(np.abs(M@M.transpose(0,2,1)-np.eye(3))));assert orth<1e-10 and np.min(np.linalg.det(M))>1-1e-10
 rings=obj['rings'];rd=[];bad=[]
 for i in th:
  if rings[i] is None:bad.append(int(i));continue
  pred=np.asarray(rings[i]);truth=P[L[i]]
  # Ring phase is not optimized on held. Symmetric nearest 10-point support
  # measures both center/radius and phase/shape residual, not surface Chamfer.
  rd.extend(cKDTree(truth).query(pred)[0]);rd.extend(cKDTree(pred).query(truth)[0])
 coons=np.asarray(obj['coons']);ruled=np.asarray(obj['ruled'])
 edge=np.zeros((n,m),bool);edge[[0,-1]]=True;edge[:,[0,-1]]=True
 cd=np.linalg.norm(coons-actual,axis=2);rld=np.linalg.norm(ruled-actual,axis=2);assert cd[edge].max()<1e-11
 hlin=np.vstack([np.interp(ht,ht[htrain],hair[htrain,k])for k in range(3)]).T
 tlin=np.vstack([np.interp(tt,tt[ttrain],centers[ttrain,k])for k in range(3)]).T
 out={'scope':'Native CC0 source geometry/API qualification only. Truth points from original GLB graph, not RGB observations or an inferred authored lock. Different construction families are descriptive; no science winner, no role/model promotion.','source':{'catalog':'https://hub.vroid.com/en/characters/5271108759876567944/models/6364672505953706157','license':'CC0 creator original source, no third-party shaders/textures used','sha256':EXPECTED},'reader_sha256':sha(a.repo/'base/qa/posed_glb.py'),'topology_reader_sha256':sha(a.repo/'base/qa/topology_gate.py'),'implementation_sha256':{s:sha(HERE/'../../base/model'/s)for s in ('curve-math.mjs','surface-math.mjs')},'analytic_independent_basis':independent_basis(),'actual_hair_basis_max_abs':basis_err,'actual_hair_curve':{'native_part':'other/3','native_raw_chart_triangles':862,'raw_boundary_cycle_edges':192,'selected_interval_points':49,'train':len(htrain),'held':len(hh),'cubic_controls':8,'coordinate_parameter':'uniform topology index (not oracle arc length)','actual_interval_polyline_length_mm':float(np.linalg.norm(np.diff(hair,axis=0),axis=1).sum()*1000),'train_fit':stats(np.linalg.norm(hp[htrain]-hair[htrain],axis=1)),'held_spline':stats(np.linalg.norm(hp[hh]-hair[hh],axis=1)),'held_piecewise_linear_training_points':stats(np.linalg.norm(hlin[hh]-hair[hh],axis=1))},'actual_tail':{'native_part':'kemomimi/0','source_triangles':320,'welded_vertices':162,'native_ring_count':16,'vertices_per_ring':10,'train_stations':len(ttrain),'held_interior_stations':len(th),'cubic_controls':6,'centerline_held':stats(np.linalg.norm(cp[th]-centers[th],axis=1)),'centerline_held_linear':stats(np.linalg.norm(tlin[th]-centers[th],axis=1)),'held_mean_radius':stats(np.abs(rp[th]-radius[th,0])),'held_ring_symmetric_nearest_sample':stats(rd)if rd else None,'invalid_negative_radius_held_stations':bad,'frame_orthogonality_max_abs':orth,'frame_determinant_min':float(np.min(np.linalg.det(M)))},'actual_tail_patch':{'native_chart_rows':int(n),'columns':int(m),'actual_source_triangles':cellfaces,'observed_boundary_points':int(edge.sum()),'held_interior_points':int((~edge).sum()),'coons_boundary_max_mm':float(cd[edge].max()*1000),'coons_held':stats(cd[~edge]),'ruled_two_edge_held':stats(rld[~edge]),'warning':'Coons sees four borders and ruled sees two; not a matched scientific comparison. No inferred G1 or collision/volume guarantee.'}}
 a.out.mkdir(parents=True,exist_ok=False)
 # Compact raster of true source geometry projection, samples, and outputs.
 fig,axs=plt.subplots(2,3,figsize=(15,9),facecolor='#f5f3ef')
 def axes(ax,x,y,title):
  ax.set_title(title,fontsize=11,fontweight='bold');ax.set_xlabel('XYZ'[x]+' (mm)');ax.set_ylabel('XYZ'[y]+' (mm)')
  ax.set_aspect('equal',adjustable='datalim');ax.grid(alpha=.18)
 for r,x in enumerate((0,2)):
  y=1;ax=axs[r,0]
  # Native actual raw chart wire context, without raw coordinates in artifact.
  ax.triplot(h.points[:,x]*1e3,h.points[:,y]*1e3,HF,color='#9ba2a9',lw=.22,alpha=.45)
  ax.plot(hair[:,x]*1e3,hair[:,y]*1e3,color='#4c5160',lw=1.6,label='Native ordered chart edge')
  ax.plot(hp[:,x]*1e3,hp[:,y]*1e3,color='#de8b25',lw=1.8,label='8-control spline')
  ax.scatter(hair[htrain,x]*1e3,hair[htrain,y]*1e3,s=7,c='#2d7791',label='Observed')
  ax.scatter(hair[hh,x]*1e3,hair[hh,y]*1e3,s=9,c='#bf4565',label='Withheld')
  axes(ax,x,y,('Hair raw chart · XY','Hair raw chart · ZY')[r]);ax.set_xlim((hair[:,x].min()-.02)*1e3,(hair[:,x].max()+.02)*1e3);ax.set_ylim((hair[:,y].min()-.02)*1e3,(hair[:,y].max()+.02)*1e3)
  ax=axs[r,1]
  ax.triplot(P[:,x]*1e3,P[:,y]*1e3,TF,color='#8b969b',lw=.45,alpha=.7)
  ax.plot(centers[:,x]*1e3,centers[:,y]*1e3,color='#444b58',lw=1.5,label='Native ring centers')
  ax.plot(cp[:,x]*1e3,cp[:,y]*1e3,color='#de8b25',lw=2,label='6-control center spline')
  for i in th:
   if rings[i] is not None:
    R=np.asarray(rings[i]);R=np.vstack((R,R[0]));ax.plot(R[:,x]*1e3,R[:,y]*1e3,c='#de8b25',lw=1,alpha=.85)
  ax.scatter(centers[th,x]*1e3,centers[th,y]*1e3,c='#bf4565',s=12,label='Withheld stations')
  axes(ax,x,y,('Native tail · XY','Native tail · ZY')[r]);used=P[np.unique(TF)];ax.set_xlim((used[:,x].min()-.02)*1e3,(used[:,x].max()+.02)*1e3);ax.set_ylim((used[:,y].min()-.02)*1e3,(used[:,y].max()+.02)*1e3)
  ax=axs[r,2]
  for A,col,lw in ((actual,'#687783',1.4),(coons,'#de8b25',1.2)):
   for line in [*A,*A.transpose(1,0,2)]:ax.plot(line[:,x]*1e3,line[:,y]*1e3,color=col,lw=lw,alpha=.85)
  ax.scatter(actual[edge,x]*1e3,actual[edge,y]*1e3,s=10,c='#2d7791')
  ax.scatter(actual[~edge,x]*1e3,actual[~edge,y]*1e3,s=15,c='#bf4565')
  for p,q in zip(actual[~edge],coons[~edge]):ax.plot([p[x]*1e3,q[x]*1e3],[p[y]*1e3,q[y]*1e3],c='#bf4565',lw=.7,alpha=.6)
  axes(ax,x,y,('Tail chart · 4 exact edges','Tail chart · withheld interior')[r])
 
 fig.suptitle('Actual CC0 GirlA native geometry · reference math qualification',fontsize=18,fontweight='bold',color='#263747')
 fig.text(.5,.928,f"Held RMS: hair spline {out['actual_hair_curve']['held_spline']['rms_mm']:.2f} mm / linear {out['actual_hair_curve']['held_piecewise_linear_training_points']['rms_mm']:.2f}  •  Tail center {out['actual_tail']['centerline_held']['rms_mm']:.2f} / {out['actual_tail']['centerline_held_linear']['rms_mm']:.2f}  •  Coons interior {out['actual_tail_patch']['coons_held']['rms_mm']:.2f} mm",ha='center',fontsize=11,color='#405367')
 fig.text(.5,.02,'Blue: observed source points   •   magenta: withheld native truth   •   orange: evaluated math output   |   Not RGB reconstruction or a role model',ha='center',fontsize=10)
 fig.tight_layout(rect=[0,.04,1,.91]);fig.savefig(a.out/'actual-shape-math.png',dpi=135);plt.close(fig)
 out['actual_plot_sha256']=sha(a.out/'actual-shape-math.png')
 (a.out/'native-result.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
 print(json.dumps(out,indent=2))
if __name__=='__main__':run()
