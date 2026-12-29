"""Source-only topology/known hem support diagnostic. No interior source coordinates used to trace rails."""
from pathlib import Path
import numpy as np,collections,json
D=Path(__file__).resolve().parent;BASE=Path('${ANIMAKE_ORIGINAL_SKIRT_STUDY}')
a=np.load(BASE/'private-skirt-uv.npz');v=np.load(BASE/'private-native-source.npz');x=np.load(BASE/'private-chart-fit-input.npz');active=v['Skirt_ids'];F=[np.searchsorted(active,a['face_index'][i:j])for i,j in zip(a['face_offsets'][:-1],a['face_offsets'][1:])]
chart=x['chart'];hem=x['hemI'][:-1];assert len(hem)==55 and x['hemI'][0]==x['hemI'][-1]
# Exact one-to-one material edges traced using existing actual quad incidence.
edges=collections.defaultdict(list)
for j,f in enumerate(F):
 for i,k in zip(f,np.roll(f,-1)):edges[tuple(sorted((int(i),int(k))))].append(j)
loops=[hem];seen=set();status='';support=[]
while True:
 r=loops[-1];nxt=np.full(len(r),-1,int);chosen=[];fail=[]
 for k,(i,j)in enumerate(zip(r,np.roll(r,-1))):
  ix=[z for z in edges[tuple(sorted((int(i),int(j))))]if z not in seen]
  if len(ix)!=1:fail.append({'ring_edge':k,'new_faces':len(ix)});continue
  z=ix[0];f=F[z]
  if len(f)!=4:fail.append({'ring_edge':k,'native_polygon_sides':len(f)});continue
  p=np.flatnonzero(f==i)[0];q=np.flatnonzero(f==j)[0]
  if (p+1)%4==q:ni,nj=f[(p-1)%4],f[(q+1)%4]
  elif (q+1)%4==p:ni,nj=f[(p+1)%4],f[(q-1)%4]
  else:raise RuntimeError('nonedge')
  for u,w in ((k,int(ni)),((k+1)%len(r),int(nj))):
   if nxt[u]>=0 and nxt[u]!=w:fail.append({'ring_edge':k,'mismatch_at_rail':u,'prior':int(nxt[u]),'current':w})
   nxt[u]=w
  chosen.append(z)
 if fail or len(np.unique(nxt))!=len(r) or len(chosen)!=len(r):
  status='first native topology transition; stop exact one-to-one rails';support.append({'next_attempt':len(loops),'usable_quad_edges':len(chosen),'first_failures':fail[:20],'unique_next_ids':len(np.unique(nxt))});break
 assert len(set(chosen))==len(chosen);seen.update(chosen);loops.append(nxt);support.append({'next_attempt':len(loops)-1,'usable_quad_edges':len(chosen)})
 assert len(loops)<25
ring=np.array(loops);u0=x['hemU'][:-1];delta=(chart[ring,0]-u0[None]+.5)%1-.5
# Only actual given hem position available as geometry input for source fold phase.
P=x['hemP'][:-1];cen=P[:,[0,2]].mean(0);r=np.linalg.norm(P[:,[0,2]]-cen,axis=1);theta=np.arctan2(P[:,2]-cen[1],P[:,0]-cen[0])
# Low angular envelope, unwrapped order described by physical native hem.
X=np.column_stack([np.ones(len(r)),*[f(k*theta)for k in (1,2)for f in (np.cos,np.sin)]]);rad=r-X@np.linalg.lstsq(X,r,rcond=None)[0]
peak=(rad>np.roll(rad,1))&(rad>=np.roll(rad,-1));val=(rad<np.roll(rad,1))&(rad<=np.roll(rad,-1))
rep={'traced_from_actual_known_hem':len(ring[0]),'rings_including_hem':len(ring),'actual_valid_quad_strips':len(seen),'status':status,'support':support,'ring_chart_v_stats':[{'min':float(chart[R,1].min()),'max':float(chart[R,1].max()),'median':float(np.median(chart[R,1])),'u_drift_median_cycle':float(np.median(np.abs(z))),'u_drift_max_cycle':float(np.max(np.abs(z))),'u_drift_count_gt_half_nominal_rail_spacing':int((np.abs(z)>.5/55).sum())}for R,z in zip(ring,delta)],'hem_radial_roughness_after_low_envelope_mm':{'min':float(rad.min()*1000),'max':float(rad.max()*1000),'peaks':int(peak.sum()),'valleys':int(val.sum()),'peak_ids':np.flatnonzero(peak).tolist(),'valley_ids':np.flatnonzero(val).tolist()}}
(D/'rail-qualification.json').write_text(json.dumps(rep,indent=2)+'\n');np.savez_compressed(D/'private-rails.npz',ring=ring,u0=u0,delta=delta,hem_radial_residual=rad,peak=peak,valley=val)
print(json.dumps(rep,indent=2))
