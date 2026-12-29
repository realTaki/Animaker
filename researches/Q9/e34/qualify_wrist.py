"""Source actual bind wrist level loops; one real visible authored developmental pose. No DQS candidate."""
from pathlib import Path
import sys,json,hashlib
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from collections import defaultdict
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
D=Path(__file__).resolve().parent;C=Path('${ANIMAKE_HISTORICAL_REPO_ROOT}');sys.path.insert(0,str(C/'base/qa'))
from posed_glb import PosedGLB
from strict_crossing_gate import exact,cross_exact
p=C/'dist/pilot/anime-pilot-quad.glb';g=PosedGLB(p);assert hashlib.sha256(p.read_bytes()).hexdigest()=='debe36af559354a29572f48dccbe0bfddf70018e7152dc8594b22494dd884ede'
name='Torso/0';i,k,_,pr=next(x for x in g.surfaces()if x[2]==name);at=pr['attributes'];P=g.array(at['POSITION']);F=g.triangles(name,pr);s=g.doc['skins'][g.nodes[i]['skin']];jids=s['joints'];jn=[g.nodes[j].get('name')for j in jids];j=g.array(at['JOINTS_0']).astype(int);w=g.array(at['WEIGHTS_0']);w=w/w.sum(1,keepdims=True)
a=np.sum(w*(j==jn.index('lowerarm_r')),axis=1);b=np.sum(w*(j==jn.index('hand_r')),axis=1);elig=(a>1e-6)&(b>1e-6)&(a+b>1-1e-6);support=(a+b>1-1e-6)
# Weld actual duplicate physical positions only; retain exact native source attributes and original face IDs.
_,ix,inv=np.unique(np.round(P,7),axis=0,return_index=True,return_inverse=True);G=inv[F]
edges=np.sort(G[:,[0,1,1,2,2,0]].reshape(-1,2),axis=1);E=np.unique(edges,axis=0);A=coo_matrix((np.ones(len(E)),(E[:,0],E[:,1])),shape=(len(ix),len(ix))).tocsr();n,lab=connected_components(A+A.T,directed=False);masses=np.unique(lab[inv[elig]]);assert len(masses)==1
mass=lab==masses[0];mf=mass[G].all(1)
# actual same physical native duplicates must not diverge under this two-joint operator.
wu=np.zeros((len(P),len(jids)))
for z in range(j.shape[1]):np.add.at(wu,(np.arange(len(P)),j[:,z]),w[:,z])
dupe=float(np.max(np.abs(wu[elig]-wu[ix[inv[elig]]])));pdupe=float(np.max(np.linalg.norm(P[elig]-P[ix[inv[elig]]],axis=1)))
sel=elig[F].any(1);known=support[F].all(1)&mf;av=a[ix];bv=b[ix];physical=P[ix]
# Native scalar isosurfaces inside real two-bone support, fixed .25/.50/.75 material levels.
loops=[]
for level in (.25,.50,.75):
 point={};edges=[];amb=0
 for f in G[known]:
  t=bv[f];ends=[]
  if np.any(abs(t-level)<1e-9):amb+=1;continue
  for u,v in zip(f,np.roll(f,-1)):
   if (bv[u]-level)*(bv[v]-level)<0:
    z=tuple(sorted((int(u),int(v))));ends.append(z)
    if z not in point:
     uu,vv=z;lam=(level-bv[uu])/(bv[vv]-bv[uu]);point[z]=float(lam)
  if len(ends)==2:edges.append(tuple(ends))
  elif ends:raise RuntimeError('invalid real crossing')
 adj=defaultdict(list)
 for u,v in edges:adj[u].append(v);adj[v].append(u)
 if not adj or any(len(v)!=2 for v in adj.values()) or amb:
  loops.append({'level':level,'qualified':False,'graph_nodes':len(adj),'edge_count':len(edges),'irregular_degree':sum(len(x)!=2 for x in adj.values()),'vertex_level_ambiguous_faces':amb});continue
 start=min(adj);ordered=[start];prev=None;cur=start
 while True:
  nxt=min(adj[cur])if prev is None else next(x for x in adj[cur]if x!=prev)
  if nxt==start:break
  if nxt in ordered:raise RuntimeError('self repeat')
  ordered.append(nxt);prev,cur=cur,nxt
  if len(ordered)>len(adj):raise RuntimeError('runaway')
 q=np.array(ordered);lam=np.array([point[z]for z in ordered]);X=physical[q[:,0]]*(1-lam[:,None])+physical[q[:,1]]*lam[:,None]
 v=X-X.mean(0);_,sv,vh=np.linalg.svd(v,full_matrices=False);area=np.linalg.norm(np.sum(np.cross(X,np.roll(X,-1,axis=0)),axis=0))*.5
 perimeter=float(np.linalg.norm(np.roll(X,-1,axis=0)-X,axis=1).sum())
 closed=(len(ordered)==len(adj));loops.append({'level':level,'qualified':bool(closed and area>0 and len(ordered)>=12),'graph_nodes':len(adj),'actual_loop_points':len(ordered),'actual_loop_edge_ids':q.tolist(),'edge_barycentric_t':lam.tolist(),'area_mm2':float(area*1e6),'perimeter_mm':perimeter*1000,'rest_plane_RMS_mm':float(sv[-1]/np.sqrt(len(X))*1000),'actual_all_one_loop':closed,'irregular_degree':0,'vertex_level_ambiguous_faces':amb})
# Actual original source development native pose, not held. Original physical same topology selected scope.
dev=[]
for clip,t in ((None,0),('Guard',.1)):
 parts={z.name:z for z in g.parts(clip=clip,time=t)};X=parts[name].points;Xp=X[ix];full=exact(Xp,G,sel);ctx={};T=X[F[sel]];lo,hi=T.min((0,1)),T.max((0,1))
 for n,z in parts.items():
  if n==name:continue
  tt=z.points[z.triangles];keep=((tt.max(1)>=lo)&(tt.min(1)<=hi)).all(1)
  if keep.any():
   pairs=cross_exact(X,F,z.points,z.triangles,selected_a=sel,selected_b=keep)
   if len(pairs):ctx[n]=len(pairs)
 points=[]
 for rr in loops:
  if not rr['qualified']:continue
  a0=np.array(rr['actual_loop_edge_ids']);t0=np.array(rr['edge_barycentric_t']);V=Xp[a0[:,0]]*(1-t0[:,None])+Xp[a0[:,1]]*t0[:,None];area=np.linalg.norm(np.sum(np.cross(V,np.roll(V,-1,axis=0)),axis=0))*.5*1e6;points.append({'level':rr['level'],'area_mm2':float(area),'ratio_bind':float(area/rr['area_mm2'])})
 dev.append({'clip':clip,'time':t,'actual_self_selected':len(full),'actual_context_strict':ctx,'actual_section_areas':points})
# Actual source rest wire and material contours only (no candidate).
fig,axs=plt.subplots(1,2,figsize=(10,4.8),layout='constrained')
for ax,plane in zip(axs,[(0,1),(0,2)]):
 X=physical;ff=G[mf];edges0=np.unique(np.sort(ff[:,[0,1,1,2,2,0]].reshape(-1,2),axis=1),axis=0)
 ax.plot(np.column_stack([X[edges0[:,0],plane[0]],X[edges0[:,1],plane[0]],np.full(len(edges0),np.nan)]).ravel()*1000,np.column_stack([X[edges0[:,0],plane[1]],X[edges0[:,1],plane[1]],np.full(len(edges0),np.nan)]).ravel()*1000,color='gray',lw=.35)
 for rr,col in zip(loops,['#dd5e3f','#2aa59f','#674c99']):
  if rr['qualified']:
   ee=np.array(rr['actual_loop_edge_ids']);a0=np.array(rr['edge_barycentric_t']);V=X[ee[:,0]]*(1-a0[:,None])+X[ee[:,1]]*a0[:,None];V=np.vstack([V,V[0]]);ax.plot(V[:,plane[0]]*1000,V[:,plane[1]]*1000,color=col,lw=2,label=f"native hand weight {rr['level']:.2f}")
 ax.axis('equal');ax.grid(alpha=.2);ax.legend(loc='best');ax.set(title=f'actual physical source wrist topology {plane}',xlabel='source mm',ylabel='source mm')
fig.suptitle('Pilot R212 native right hand/wrist: original physical actual wire and material level loops\nOriginal bind data, only true two-bone support, no candidate');fig.savefig(D/'actual-source-material-loops.jpg',dpi=150)
out={'actual_native_source_sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'primitive':name,'native_source_raw_V':len(P),'native_source_physical_V':len(ix),'true_hand_component':int(masses[0]),'hand_component_physical_V':int(mass.sum()),'hand_component_T':int(mf.sum()),'raw_eligible_two_bone_rows':int(elig.sum()),'physical_eligible_two_bone_rows':int(np.unique(inv[elig]).size),'strong_eligible':int((elig&(np.minimum(a,b)>=.075)).sum()),'actual_selected_T':int(sel.sum()),'duplicate_weight_max_error':dupe,'duplicate_P_max_error_mm':pdupe*1000,'actual_weight_level_loops':loops,'development_native_poses':dev,'no_candidate_or_held_surface':True}
# IDs/weights are exact source-derived private data; public aggregate no raw native mesh.
(D/'private-material-loops.json').write_text(json.dumps(out,indent=2)+'\n')
for r in loops:r.pop('actual_loop_edge_ids',None);r.pop('edge_barycentric_t',None)
(D/'actual-wrist-qualification.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
