"""Post-fit source-only observation-analysis, same 8 preexisting view angles.
No new view, no fitting, no point/edge data exported; aggregate visibility only.
"""
from pathlib import Path
import hashlib,json,collections,time
import numpy as np
from scipy.ndimage import binary_fill_holes,binary_dilation,distance_transform_edt
HERE=Path(__file__).resolve().parent;PARENT=HERE.parent
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
fp=HERE/'frozen-candidates.json';assert (HERE/'BEFORE_HELD_SHA256').read_text().split()[0]==sha(fp)
script=(PARENT/'isolated_cap_fringe_private.py').read_text().split('from scipy.ndimage import label,binary_fill_holes',1)[0]
ns={'__file__':str(PARENT/'isolated_cap_fringe_private.py')};exec(compile(script,str(PARENT/'isolated_cap_fringe_private.py'),'exec'),ns)
P=ns['P'];I=ns['I'][ns['cap']];R0=ns['render'];target=ns['target'];scale=ns['scale'];cap=ns['cap']
Q,inv=np.unique(P,axis=0,return_inverse=True);F=inv[I];E=collections.defaultdict(list)
for j,t in enumerate(F):
 for a,b in zip(t,np.roll(t,-1)):E[tuple(sorted((int(a),int(b))))].append(j)
boundary=sorted([k for k,v in E.items()if len(v)==1]);assert len(boundary)==20
def samples(edges):
 # Same parameter t along actual fixed edge in all cameras; raw IDs/coordinates
 # remain local. 21 point sample per edge including endpoints.
 p=np.array(edges);a,b=Q[p[:,0]],Q[p[:,1]]
 return (a[:,None,:]+np.linspace(0,1,21)[None,:,None]*(b-a)[:,None,:]).reshape(-1,3)
B=samples(boundary);vv=[];hv=[];rr=[]
def visible_points(A,z,R):
 u=(A-target)@R.T;x=np.floor(320+scale*u[:,0]).astype(int);y=np.floor(320-scale*u[:,1]).astype(int);best=np.full(len(A),np.inf)
 for dx in [-2,-1,0,1,2]:
  for dy in [-2,-1,0,1,2]:
   xx=x+dx;yy=y+dy;ok=(xx>=0)&(xx<640)&(yy>=0)&(yy<640);delta=np.abs(z[yy[ok],xx[ok]]-u[ok,2]);best[ok]=np.minimum(best[ok],delta)
 return x,y,(best<=2.5/scale)
def mask_sites(x,y,v):
 m=np.zeros((640,640),bool);ok=v&(x>=0)&(x<640)&(y>=0)&(y<640);m[y[ok],x[ok]]=1;return m
rec=json.loads((PARENT/'isolated_cap_fringe_private/observation-receipt.json').read_text())
tris=P[I];fn=np.cross(tris[:,1]-tris[:,0],tris[:,2]-tris[:,0])
for split,obs in rec['views'].items():
 for r in obs:
  y,e=r['yaw_deg'],r['elevation_deg'];_,z,tid,m,c=R0(cap,y,e);R=np.array(c['view_rotation_R'])
  assert m.sum()==r['isolated_area'] and np.allclose(R,r['view_rotation_R'])
  h=binary_fill_holes(m)&~m;hb=binary_dilation(h)&m
  x,yb,vis=visible_points(B,z,R);sites=mask_sites(x,yb,vis)
  # True actual geometric edge visibility; apparent orientation silhouette
  # candidate edge has one front-facing and one back-facing incident face.
  face=(fn@R[2])>0
  app=[k for k,fs in E.items() if len(fs)==2 and face[fs[0]]!=face[fs[1]]]
  if app:
   A=samples(app);xa,ya,va=visible_points(A,z,R);ap=mask_sites(xa,ya,va)
  else:ap=np.zeros_like(sites)
  distb=distance_transform_edt(~sites) if sites.any() else np.full(m.shape,np.inf)
  dista=distance_transform_edt(~ap) if ap.any() else np.full(m.shape,np.inf)
  hole_near_boundary=(distb<=2.5)&hb;hole_near_app=(dista<=2.5)&hb
  hbcount=int(hb.sum());rr.append(dict(split=split,yaw=r['yaw_deg'],elev=e,source_hole_pixels=int(h.sum()),hole_inner_rim_pixels=hbcount,
      true_open_boundary_edges=20,visible_boundary_sample_count=int(vis.sum()),
      hole_rim_near_open_boundary=int(hole_near_boundary.sum()),
      hole_rim_near_apparent_orientation_edge=int(hole_near_app.sum()),
      open_boundary_coverage=float(hole_near_boundary.sum()/hbcount)if hbcount else None,
      apparent_edge_coverage=float(hole_near_app.sum()/hbcount)if hbcount else None))
  # source open-edge samples that are on observed hole rim and visible
  rimdist=distance_transform_edt(~hb) if hb.any() else np.full(m.shape,np.inf)
  on=np.zeros(len(B),bool);ok=(x>=0)&(x<640)&(yb>=0)&(yb<640);on[ok]=vis[ok]&(rimdist[yb[ok],x[ok]]<=2.5)
  vv.append(vis);hv.append(on)
  print(split,r['yaw_deg'],e,'hole rim',hbcount,'open edge coverage',rr[-1]['open_boundary_coverage'],'apparent',rr[-1]['apparent_edge_coverage'],'open visible',int(vis.sum()),flush=True)
vv=np.asarray(vv);hv=np.asarray(hv)
# Corresponding original boundary samples visible across nonparallel cameras,
# only aggregate counts; not handed to fitter as source point data.
angles=[(r['yaw'],r['elev'])for r in rr];multi=np.zeros(len(B),bool);inner=np.zeros(len(B),bool);pitch=np.zeros(len(B),bool)
for i,(y,e) in enumerate(angles):
 for j,(yy,ee) in enumerate(angles[:i]):
  if abs((y-yy+180)%360-180)>=30:
   multi|=vv[i]&vv[j];inner|=hv[i]&hv[j]
  if abs(e-ee)>=15:pitch|=vv[i]&vv[j]
result=dict(scope='Posterior true cap source edge observability only, no new views or raw edge/coordinate exports. A hole rim apparent contour may move with camera and is not inherently a stable true 3D seam.',source_closed_boundary_edge_count=20,fixed_boundary_sample_count=len(B),at_least_two_30deg_yaw_separated_visible_sample_count=int(multi.sum()),at_least_two_30deg_yaw_separated_visible_on_hole_rim_count=int(inner.sum()),at_least_two_15deg_pitch_separated_visible_sample_count=int(pitch.sum()),multi_yaw_boundary_edges_with_at_least_one_sample=int(multi.reshape(20,21).any(1).sum()),inner_rim_multi_yaw_boundary_edges_with_at_least_one_sample=int(inner.reshape(20,21).any(1).sum()),multi_pitch_boundary_edges_with_at_least_one_sample=int(pitch.reshape(20,21).any(1).sum()),inner_rim_and_multi_pitch_sample_count=int((inner&pitch).sum()),inner_rim_and_multi_pitch_edges_with_at_least_one_sample=int((inner&pitch).reshape(20,21).any(1).sum()),sample_definition="21 equally spaced sample events per boundary edge including shared endpoints; counts not unique physical landmarks.",views=rr)
p=HERE/'cap-observability-aggregate.json';p.write_text(json.dumps(result,indent=2,allow_nan=False));print('AGG',len(B),multi.sum(),inner.sum(),pitch.sum(),sha(p),flush=True)
