"""Visible two-view only observed section proxy, relative phase observability. No private evaluator data."""
from pathlib import Path
import numpy as np,json,hashlib
from PIL import Image
from scipy.ndimage import gaussian_filter1d
D=Path(__file__).parent;T=D/'train';C=json.load(open(T/'packet.json'));sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();assert all(sha(T/k)==v for k,v in C['mask_files'].items());S=C['size'];px=C['metric_pixel_size_m'];center=np.array(C['center_m']);IDs=C['source_group'];out={};R={}
for k in IDs:
 vs=[np.array(Image.open(T/f'id{k}-iso-{a}.png'))>0 for a in C['train_yaw']];valid=vs[0].any(1)&vs[1].any(1);ys=np.flatnonzero(valid);assert len(ys)>100 and np.all(np.diff(ys)==1);xzs=[];wh=[];stats=[]
 for y in ys:
  bb=[np.flatnonzero(x[y]) for x in vs];minx=np.array([b.min()+.5 for b in bb]);maxx=np.array([b.max()+.5 for b in bb]);xz=center[[0,2]]-(.5*(minx+maxx)-S/2)*px;half=.5*(maxx-minx+1)*px;xzs.append(xz);wh.append(half)
  stats.append([int(np.sum(np.diff(b)>1)+1)for b in bb])
 y=center[1]-(ys+.5-S/2)*px;P=np.array(xzs);W=np.array(wh);R[k]={'source_rows':ys,'Y_m':y,'center_xz_m':P,'half_support_xz_m':W};out[str(k)]={'common_actual_isolated_rows':len(ys),'row_min_max':ys[[0,-1]].tolist(),'source_mask_vertical_span_mm':float(np.ptp(y)*1000),'both_single_pixel_run_rows':int((np.array(stats)==1).all(1).sum()),'yaw180_single_runs':int((np.array(stats)[:,0]==1).sum()),'yaw90_single_runs':int((np.array(stats)[:,1]==1).sum())}
common=np.array(sorted(set.intersection(*[set(R[i]['source_rows'])for i in IDs])));assert len(common)>100 and np.all(np.diff(common)==1);allC=np.stack([R[k]['center_xz_m'][np.searchsorted(R[k]['source_rows'],common)]for k in IDs]);mean=allC.mean(0);d=allC-mean;r=np.linalg.norm(d,axis=-1);th=np.unwrap(np.arctan2(d[:,:,1],d[:,:,0]),axis=1);phase={};# proxy threshold r>=max(4mm,4px), fixed for qualification before seeing output
threshold=max(.004,4*px);u=np.linspace(0,1,len(common));
for j,k in enumerate(IDs):
 eligible=r[j]>=threshold;lo=np.where(eligible)[0];trans=np.diff(th[j]);edge=eligible[:-1]&eligible[1:];ds=th[j,lo[-1]]-th[j,lo[0]];phase[str(k)]={'proxy_min_radius_mm':float(r[j].min()*1000),'proxy_median_radius_mm':float(np.median(r[j])*1000),'proxy_qualified_rows':int(eligible.sum()),'proxy_qualified_fraction':float(eligible.mean()),'eligible_endpoint_phase_turns':float(ds/(2*np.pi)),'qualified_phase_step_max_deg':float(np.degrees(abs(trans[edge]).max()))if edge.any()else None,'distal_phase_change_deg':float(np.degrees(th[j,-1]-th[j,len(common)//2])),'source_distal_proxy_radius_mm':r[j,-1]*1000}
# Source visible owner overlap counts: actual group visible opaque IDs among pixels within 2+ isolated source owner support.
order={}
for yaw in C['train_yaw']:
 masks={k:np.array(Image.open(T/f'id{k}-iso-{yaw}.png'))>0 for k in IDs};own=np.array(Image.open(T/f'group-id-{yaw}.png'));vis={}
 for k in IDs:
  for j in IDs:
   if k>=j:continue
   z=masks[k]&masks[j];vis[f'{k}-{j}']={'isolated_overlap_px':int(z.sum()),'owner_first_visible_px':int((z&(own==k)).sum()),'owner_second_visible_px':int((z&(own==j)).sum()),'other_selected_owner_visible_px':int((z&(own!=k)&(own!=j)).sum())}
 order[str(yaw)]=vis
rec={'scope':'Source proxy from two actual isolated orthographic masks only, common image-Y section midpoint and half extent (axis support not true physically centered ellipse); relative radial phase around mean four proxy centers. Quantization/radius threshold=max4mm,4px; real source shape asymmetry and hidden cross-section covariance unobservable. Phase changes are descriptive, not true braid identity/winding. Actual source opaque group visible owner labels provide limited image-space layer ordering observations.','threshold_mm':threshold*1000,'common_rows':len(common),'common_row_minmax':[int(common[0]),int(common[-1])],'members':out,'relative_phase':phase,'actual_source_owner_order_observations':order};(D/'source-observed-phase.json').write_text(json.dumps(rec,indent=2));print(json.dumps({'common_rows':len(common),'members':out,'phase':phase},indent=2))
