"""Actual source-only body/sock radial section support and true native attachment feasibility, no candidate."""
import numpy as np,collections,json
from pathlib import Path
D=Path(__file__).resolve().parent;BASE=Path('${ANIMAKE_PRIOR_GARMENT_STUDY}')
a=np.load(BASE/'private-native-source.npz');P=a['SiroinoSotai_PC_P'];F=a['SiroinoSotai_PC_F'];Q=a['Socks_P'];G=a['Socks_F'];bones=a['bones'];B=a['bind']
# Use actual native skeleton line for positive X leg measurement frame. No garment interior as camera/axis input.
names=['UpperLeg_L','LowerLeg_L','Foot_L'];ix=[bones.tolist().index(n)for n in names];joint=B[ix,:3,3];top=np.load(D/'private-sock-ring-roster.npz')['rings'][0];lo=.280;hi=float(Q[top,1].mean())
# Native actual body triangles with the complete +X leg slab and cut-plane crossing support.
sel=(P[F][:,:,0].min(1)>0)&(P[F][:,:,1].max(1)>=lo)&(P[F][:,:,1].min(1)<=hi);T=P[F[sel]]
sock=Q[G[(Q[G][:,:,0].min(1)>0)]]
def center(y):
 j=joint[::-1];return np.array([np.interp(y,j[:,1],j[:,0]),y,np.interp(y,j[:,1],j[:,2])])
def intersect(T,o,d):
 e1=T[:,1]-T[:,0];e2=T[:,2]-T[:,0];h=np.cross(d,e2);det=np.einsum('ij,ij->i',e1,h);ok=np.abs(det)>1e-12;inv=np.divide(1.,det,out=np.zeros_like(det),where=ok);s=o-T[:,0];u=inv*np.einsum('ij,ij->i',s,h);q=np.cross(s,e1);v=inv*(q@d);r=inv*np.einsum('ij,ij->i',e2,q);ok&=(u>=-1e-9)&(v>=-1e-9)&(u+v<=1+1e-9)&(r>0)
 return np.unique(np.round(r[ok],10))
ys=np.array([.29,.33,.37,.41,.45,.49,.53,.57]);angles=(np.arange(24)+.5)*2*np.pi/24
rows=[]
for y in ys:
 gaps=[];bcount=[];scount=[]
 o=center(y)
 for t in angles:
  d=np.array([np.cos(t),0,np.sin(t)]);b=intersect(T,o,d);s=intersect(sock,o,d);bcount.append(len(b));scount.append(len(s))
  if len(b)==len(s)==1:gaps.append((s[0]-b[0])*1000)
 rows.append({'development_y_mm':float(y*1000),'expected_rays':len(angles),'unique_body_hits':sum(n==1 for n in bcount),'unique_sock_hits':sum(n==1 for n in scount),'joint_qualified':len(gaps),'actual_source_gap_mm_min_med_max':[float(np.min(gaps)),float(np.median(gaps)),float(np.max(gaps))]if gaps else [],'actual_source_gap_nonpositive':int(sum(x<=0 for x in gaps))})
# Source body topology to clip; measure native raw candidate region feasibility without actual mesh output.
def edges_at_plane(T,y):
 e=[]
 for f in T:
  if np.any(np.abs(f[:,1]-y)<1e-10):continue
  q=[]
  for u,v in zip(f,np.roll(f,-1,axis=0)):
   if (u[1]-y)*(v[1]-y)<0:q.append(u+(v-u)*(y-u[1])/(v[1]-u[1]))
  if len(q)==2:e.append(q)
 E=np.array(e);P=np.round(E.reshape(-1,3),8);x,inv=np.unique(P,axis=0,return_inverse=True);g=collections.defaultdict(set)
 for u,v in inv.reshape(-1,2):g[u].add(v);g[v].add(u)
 todo=set(g);sizes=[]
 while todo:
  k=todo.pop();seen={k};stack=[k]
  while stack:
   u=stack.pop()
   for v in g[u]:
    if v not in seen:seen.add(v);stack.append(v);todo.discard(v)
  sizes.append({'V':len(seen),'closed_cycle':all(len(g[x])==2 for x in seen)})
 return {'edge_segments':len(E),'boundary_cycles':sizes,'finite':bool(np.isfinite(E).all())}
rep={'actual_body_region_candidate_source_faces':int(sel.sum()),'nominal_body_band_m':[lo,hi],'actual_top_sock_rim_points':len(top),'source_body_axis_native_joints':names,'source_body_cut_lower':edges_at_plane(T,lo),'source_body_cut_upper':edges_at_plane(T,hi),'source_sock_cut_lower':edges_at_plane(sock,lo),'observed_development_rays_actual_geometry_diagnostic_only':rows,'note':'Native true source radial intersections used only to qualify real tight-body support and source variation, not candidate fit input; later fit would use calibrated quantized visible 2D correspondence on predeclared train station marks. No held views/poses or model constructed.'}
(D/'tight-body-source-qualification.json').write_text(json.dumps(rep,indent=2)+'\n');print(json.dumps(rep,indent=2))
