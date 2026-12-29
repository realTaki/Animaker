"""Observation-only C existing unmodified shared arm base field and prior Pilot profile."""
import importlib.util,json,time,subprocess,sys,hashlib
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parent;AB=Path(sys.argv[1]);sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,x):p.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def main():
 start=time.monotonic();spec=importlib.util.spec_from_file_location('common',AB/'fit.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);o=m.Obs();rig=np.load(AB/'observation/rig-only.npz');x=np.linspace(o.cuts[0],o.cuts[1],9);h=o.support(x);half=(h[:,::2]+h[:,1::2])*.5;assert np.all(half>0);rad=np.exp(np.log(half).mean(1));xi=np.linspace(o.cuts[0],o.cuts[1],15)[1:-1];save(D/'field-observations.json',{'origin':rig['origin'].tolist(),'joints':{n:p.tolist()for n,p in zip(rig['joints'],rig['bind'][:,:3,3])},'samples':[{'x':float(t),'radius':float(r)}for t,r in zip(x,rad)],'final_x':xi.tolist(),'observation_packet_sha':sha(AB/'observation/packet.json')})
 q=time.monotonic();subprocess.run(['node','arm-adapter.mjs'],cwd=D,check=True);fieldwall=time.monotonic()-q;ff=json.load(open(D/'field-candidates.json'));rows=[];best=None;meshSec=0.;rasterSec=0.
 for z in ff['proposals']:
  if time.monotonic()-start>=60:break
  if z['failed_brackets']>0:rows.append({'proposal':z['index'],'failed_brackets':z['failed_brackets']});continue
  q=time.monotonic();ring=np.asarray(z['points']);assert ring.shape==(13,16,3);phi=np.arange(16)*2*np.pi/16
  # Exactly same observed cuff release blend as A/B.
  for side,cut in enumerate(o.cuts):
   a=np.clip(np.abs(xi-cut)/.018,0,1);a=a*a*(3-2*a);ring[:,:,1:]=ring[:,:,1:]*a[:,None,None]+o.cuff_sample(side,phi)[None,:,:]*(1-a[:,None,None])
  P,F,cu,order=o.make(ring);mesh=time.monotonic()-q;meshSec+=mesh;q=time.monotonic();cost,iou,rt=o.train_score(P,F);sec=time.monotonic()-q;rasterSec+=sec;row={'proposal':z['index'],'alpha':z['alpha'],'offset_m':z['offset'],'field_ms':z['field_ms'],'mesh_seconds':mesh,'raster_seconds':sec,'training_mean_contour_px':cost,'training_mean_IoU':iou,'train':rt,'actual_profile':z['profile_arm']};rows.append(row)
  key=(cost,-iou,z['index'])
  if best is None or key<best[0]:best=(key,P,F,cu,order,ring,row)
 assert best is not None;k,P,F,cu,order,ring,row=best;W=o.weights(P,cu,order);np.savez_compressed(D/'C-geometry.npz',P=P,F=F,W=W,cuff0=cu[0],cuff1=cu[1],order0=order[0],order1=order[1],rings=ring)
 rec={'scope':'Actual existing canonical unmodified createBody/figureOf/arm and actual existing Pilot profile, mapped declared source native rig. Adjustable scalar girth prior scale and observation-adaptation; no source mesh/held supplied. Same native low cage boundary, skin weights and source masks.','proposal_count':len(rows),'total_wall_seconds':time.monotonic()-start,'existing_native_field_total_compute_seconds':ff['seconds'],'node_field_call_wall_seconds':fieldwall,'mesh_assembly_seconds':meshSec,'raster_seconds':rasterSec,'all_proposals':rows,'chosen':row,'actual_low':m.quality(P,F),'original_profile_arm':ff['source_prior_profile_arm'],'original_armBlend':ff['original_armBlend'],'original_wristExtension':ff['original_wristExtension'],'source_matched_prior_scale':ff['prior_scale'],'native_mapped_UP':ff['mapped_native_UP'],'native_mapped_LOW':ff['mapped_native_LOW'],'geometry_sha':sha(D/'C-geometry.npz')};save(D/'fit-receipt.json',rec);print({k:v for k,v in rec.items()if k not in ['all_proposals','chosen']},flush=True);print('chosen',row,flush=True)
if __name__=='__main__':main()
