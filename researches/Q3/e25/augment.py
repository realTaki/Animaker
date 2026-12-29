"""Actual same frozen known-camera observed ray cones, with unchanged original direct 3px support. No native source geometry access."""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
import sys,json,time,hashlib,importlib.util
from pathlib import Path
from types import SimpleNamespace
D0=Path(__file__).resolve().parent;E=Path(sys.argv[1]);U=Path(sys.argv[2]);BR=Path(sys.argv[3]);sys.path.insert(0,str(U/'scripts'));os.environ['HAIR_PROJECT']=str(E/'fit-input')
from base import *
import geo
from scipy.spatial import cKDTree
from scipy.ndimage import distance_transform_edt,map_coordinates
sp=importlib.util.spec_from_file_location('bridge',BR);bridge=importlib.util.module_from_spec(sp);sp.loader.exec_module(bridge)
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,x):p.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def camera(k):
 c,r,u,f=cam(k);return SimpleNamespace(axes=np.stack([r,u,f]),target=c-D*f,distance=D,span=HH*SC,size=(HH,W))
def slab(c,d,lo,hi):
 a=0.;b=np.inf
 for j in range(3):
  if abs(d[j])<1e-14:
   if c[j]<lo[j] or c[j]>hi[j]:return None
   continue
  v=sorted([(lo[j]-c[j])/d[j],(hi[j]-c[j])/d[j]]);a=max(a,v[0]);b=min(b,v[1])
 return (a,b)if b>a else None
def runs(z,valid):
 ids=np.flatnonzero(valid)
 if not len(ids):return []
 groups=np.split(ids,np.flatnonzero(np.diff(ids)>1)+1)
 return [[float(z[i[0]]),float(z[i[-1]]),int(len(i))]for i in groups]
def stat(a):
 a=np.asarray(a,float);return {'count':len(a),'mean':float(a.mean()),'p95':float(np.quantile(a,.95)),'max':float(a.max())}if len(a)else{'count':0}
def main():
 st=time.monotonic()
 original=json.load(open(E/'support-diagnostic-private.json'));r24=json.load(open(E/'sheet-fit-receipt-private.json'))
 assert sha(E/'support-diagnostic-private.json')=='6159966797c9895cdb1c6f9c157851d88932a07251e2c92d1eb4fa6411fc99de'
 assert sha(BR)=='a395bc63ed32189453a5fd61dfcd572fdc738da97a63d8bf91dd0c60592fec3c'
 assert sha(E/'handoff/SHA256SUMS')=='570111f7195a9ac3ef736b419f8c50573bd12219203860786c98e8e9cac3b0ca'
 assert sha(E/'fit-input/work/hair.npz')=='90e4af7770910a500cb39e6b68d06055b4756829ccadb3a2b4903de2f8891ade'
 assert sha(E/'fit-input/work/masks.npy')=='5682724e54327dd50775aba3a7b6ca0bd0e34f37f6ba9bf29f1f354ba94f7067'
 k,a,b,sink=geo.SHEET['tail'];a,b=[geo.snap(geo.curve(geo.rd(s),30),k)for s in(a,b)];a[-1]=b[-1]=(a[-1]+b[-1])/2;tn=geo.unit(b-a+1e-9);ins=np.minimum(1.2,np.linalg.norm(b-a,axis=1)*.25)[:,None];Q=np.vstack([a+tn*ins,b-tn*ins])
 # Actual camera convention: bridge at true raster-edge-centre +0.5 and known upstream index coordinate.
 cp=camera(k);c,d=bridge.pixel_ray(cp,Q+.5);c0,d0=ray(Q,k);origin_error=float(np.max(abs(c-c0)));dir_error=float(np.max(abs(d-d0)));assert max(origin_error,dir_error)<1e-10
 # Original direct depth computation exactly as upstream Field.lift before smoothing.
 cloud=np.load(R+'work/hair.npz');keep=np.abs((cloud['k']-k+NF//2)%NF-NF//2)<=15;P=cloud['P'][keep];u,z=proj(P,k);tree=cKDTree(u);lists=tree.query_ball_point(Q,3.);counts=np.array([len(x)for x in lists]);direct=np.full(60,np.nan)
 for i,l in enumerate(lists):
  if len(l)<5:continue
  v=np.sort(z[l]);near=v[int(len(v)*.12)];direct[i]=np.median(v[v<near+.012])
 assert counts[:30].tolist()==original['support']['A-first']['per_station_counts'] and counts[30:].tolist()==original['support']['B-second']['per_station_counts']
 # Positive slab through observation-derived volume only, camera-axis depth samples at exactly1mm.
 lo=np.array(CFG['volume']['min']);hi=np.array(CFG['volume']['max']);fw=cam(k)[3];mult=-(d@fw);zs=[];pts=[];sample_ids=[]
 for i in range(60):
  t=slab(c[i],d[i],lo,hi);zz=np.arange(np.ceil(t[0]*mult[i]*1000),np.floor(t[1]*mult[i]*1000)+1,dtype=float)/1000 if t is not None else np.array([],float)
  zs.append(zz);pts.append(c[i]+d[i]*(zz/mult[i])[:,None]);sample_ids.extend([i]*len(zz))
 P=np.vstack(pts);assert len(P)>0;valid=np.ones(len(P),bool);direct_ids=np.flatnonzero(np.isfinite(direct));DP=c[direct_ids]+d[direct_ids]*(direct[direct_ids]/mult[direct_ids])[:,None];worst=np.full(len(DP),np.inf);bad_view_n=np.zeros(len(DP),int)
 M=np.load(R+'work/masks.npy',mmap_mode='r');assert M.shape==(192,512,512);max_proj_error=0.;elapsed_masks=time.monotonic()
 for j in range(NF):
  mask=M[j]>0;sd=distance_transform_edt(mask)-distance_transform_edt(~mask)
  # Independent bridge projection agreement using deterministic actual observed ray sample subset.
  sample=P[np.linspace(0,len(P)-1,17,dtype=int)];xy0,dep=proj(sample,j);xy1,_,_=bridge.projection_jacobian(camera(j),sample);max_proj_error=max(max_proj_error,float(np.max(abs(xy0-(xy1-.5)))))
  assert max_proj_error<1e-9
  ids=np.flatnonzero(valid)
  if len(ids):
   xy,z=proj(P[ids],j);inview=(z>0)&(xy[:,0]>=0)&(xy[:,0]<=W-1)&(xy[:,1]>=0)&(xy[:,1]<=HH-1);dist=map_coordinates(sd,[xy[:,1],xy[:,0]],order=1,mode='constant',cval=-1e8);valid[ids]&=inview&(dist>=-1.0)
  xy,z=proj(DP,j);dist=map_coordinates(sd,[xy[:,1],xy[:,0]],order=1,mode='constant',cval=-1e8);worst=np.minimum(worst,dist);bad_view_n+=dist<-1.
 elapsed_masks=time.monotonic()-elapsed_masks
 # Explicitly only original observer-certified distal feature pair; no moving silhouette-extrema track.
 g=json.load(open(E/'guide-qualification-private.json'));kp=g['packed_tip_j'];obs=[{'view_id':'guide-tip','camera':camera(k),'xy':np.array(g['rail_a'][-1])+.5,'visibility':'visible','sigma_px':1.},{'view_id':'alternate-tip','camera':camera(kp),'xy':np.array(g['tip_observed'])+.5,'visibility':'visible','sigma_px':1.}]
 tip=bridge.triangulate_track(obs,min_angle_deg=30,max_condition=10,max_rms_px=2,max_error_px=2,min_views=2)
 rows=[];off=0;depths=np.full(60,np.nan);prov=[]
 for i,zz in enumerate(zs):
  g0=valid[off:off+len(zz)];off+=len(zz);rr=runs(zz,g0);single=len(rr)==1 and rr[0][2]>=2;wid=(rr[0][1]-rr[0][0]+.001)*1000 if single else None;q=single and wid<=12+1e-9
  row={'rail':i//30,'station':i%30,'raw_local_count':int(counts[i]),'direct_depth_m':float(direct[i])if np.isfinite(direct[i])else None,'feasible_intervals':rr,'single_width_mm':float(wid)if wid is not None else None,'sample_count':len(zz),'feasible_sample_count':int(g0.sum()),'interval_qualified':bool(q)}
  if np.isfinite(direct[i]):
   depths[i]=direct[i];prov.append('direct-flow')
   ix=np.where(direct_ids==i)[0][0];row.update({'direct_min_signed_silhouette_px':float(worst[ix]),'direct_outside_tol_view_count':int(bad_view_n[ix])})
  elif q:depths[i]=(rr[0][0]+rr[0][1])*.5;prov.append('interval-inferred')
  else:prov.append('unknown')
  row['provenance']=prov[-1];row['chosen_depth_m']=float(depths[i])if np.isfinite(depths[i])else None;rows.append(row)
 assert off==len(valid)
 agg=[]
 for i in range(2):
  a=rows[i*30:(i+1)*30];m=np.array(prov[i*30:(i+1)*30]);n=int((m!='unknown').sum());agg.append({'rail':i,'direct':int((m=='direct-flow').sum()),'added_interval':int((m=='interval-inferred').sum()),'unknown':int((m=='unknown').sum()),'combined':n,'required':24,'gate':n>=24,'added_width_mm':stat([r['single_width_mm']for r in a if r['provenance']=='interval-inferred']),'empty':sum(not r['feasible_intervals']for r in a if r['provenance']!='direct-flow'),'disjoint':sum(len(r['feasible_intervals'])>1 for r in a if r['provenance']!='direct-flow'),'direct_outside_tol_any_view':sum(r.get('direct_outside_tol_view_count',0)>0 for r in a)})
 tipok=tip['status']=='accepted';passed=all(a['gate']for a in agg) and tipok
 out={'scope':'Exact same frozen actual source-observed RGB/mask/cloud; no hidden truth nor held; direct raw unchanged, narrow feasible silhouette interval explicitly inferred, not direct depth.','original_e24_scalar_receipt_sha':sha(E/'handoff/result-source-safe.json'),'bridge_sha':sha(BR),'camera_audit':{'max_projection_agreement_px':max_proj_error,'pixel_ray_origin_error_m':origin_error,'pixel_ray_direction_error':dir_error},'actual_observer_tip_bridge':tip,'actual_192_train_cones':192,'actual_ray_grid_samples':len(P),'feasible_samples':int(valid.sum()),'actual_projection_seconds':elapsed_masks,'rails':agg,'station_provenance':rows,'tip_gate':tipok,'coverage_gate':passed,'seconds':time.monotonic()-st,'held_acquired':False,'candidate_constructed':False}
 save(D0/'augmentation-result-private.json',out)
 # Preserve unknowns NaN as private actual raw observation only; prior interpolation downstream iff full gate.
 np.savez_compressed(D0/'augmentation-observations-private.npz',q=Q,depth=depths,provenance=np.array(prov),counts=counts)
 print({'rails':agg,'tip':{k:v for k,v in tip.items()if k not in ['xyz','rows','nominal_covariance_world','ray_singular_values','data_singular_values','seed_data_singular_values']},'camera_error':max_proj_error,'coverage_gate':passed,'seconds':out['seconds']},flush=True)
 return 0 if passed else 2
if __name__=='__main__':sys.exit(main())
