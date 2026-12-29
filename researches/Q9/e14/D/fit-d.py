"""Actual original C field with a source-visible, full fixed center/ellipsoid adapter."""
import importlib.util,json,time,subprocess,sys,hashlib
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parent;AB=Path(sys.argv[1])
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,x):p.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def main():
 start=time.monotonic()
 spec=importlib.util.spec_from_file_location('common',AB/'fit.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
 o=m.Obs();rig=np.load(AB/'observation/rig-only.npz');origin=rig['origin'];joints={n:p for n,p in zip(rig['joints'],rig['bind'][:,:3,3])}
 # Exact C scalar observation packet. No actual interior geometry.
 x=np.linspace(o.cuts[0],o.cuts[1],9);h=o.support(x);half=(h[:,::2]+h[:,1::2])*.5;assert np.all(half>0);rad=np.exp(np.log(half).mean(1));xi=np.linspace(o.cuts[0],o.cuts[1],15)[1:-1]
 save(D/'field-observations.json',{'origin':origin.tolist(),'joints':{n:p.tolist()for n,p in joints.items()},'samples':[{'x':float(t),'radius':float(r)}for t,r in zip(x,rad)],'final_x':xi.tolist(),'observation_packet_sha':sha(AB/'observation/packet.json')})
 t=time.monotonic()
 u=o.axes[::2];assert len(u)==4 and np.allclose(o.axes[1::2],-u);mid=(h[:,::2]-h[:,1::2])*.5
 center=np.linalg.lstsq(u,mid.T,rcond=None)[0].T
 L=np.c_[u[:,0]**2,2*u[:,0]*u[:,1],u[:,1]**2];coef=np.linalg.lstsq(L,(half**2).T,rcond=None)[0].T
 Q=np.stack([coef[:,0],coef[:,1],coef[:,1],coef[:,2]],axis=1).reshape(-1,2,2)
 eig,V=np.linalg.eigh(Q);assert np.all(eig>0) and np.all(np.isfinite(eig))
 S=(V*np.sqrt(eig)[:,None,:])@V.transpose(0,2,1);S/=np.linalg.det(S)[:,None,None]**.5
 c=np.stack([np.interp(xi,x,center[:,i])for i in range(2)],axis=1)
 si=np.stack([np.interp(xi,x,S[:,i,j])for i in range(2)for j in range(2)],axis=1).reshape(-1,2,2)
 assert np.all(np.linalg.eigvalsh(si)>0);si/=np.linalg.det(si)[:,None,None]**.5
 # Exact C arm-center implementation: upper/lower line, extension does not change its slope.
 shoulder,elbow,wrist=[joints[k]for k in ['UpperArm_L','LowerArm_L','Hand_L']]
 pp=np.array([a+(b-a)*((xx+origin[0]-a[0])/(b[0]-a[0])) for xx in xi for a,b in [(shoulder,elbow)if xx+origin[0]<=elbow[0]else(elbow,wrist)]])-origin
 assert np.max(np.abs(pp[:,0]-xi))<1e-12
 adaptSec=time.monotonic()-t
 save(D/'adapter-private.json',{'x':x.tolist(),'fit_center':center.tolist(),'Q':Q.tolist(),'S':S.tolist(),'xi':xi.tolist(),'centers':c.tolist(),'stretches':si.tolist(),'base_centers':pp.tolist(),'mean_center_fit_support_error_mm':float(np.mean(abs(center@u.T-mid))*1000),'mean_halfwidth_fit_error_mm':float(np.mean(abs(np.sqrt(np.einsum('ki,nij,kj->nk',u,Q,u))-half))*1000),'center_shift_max_mm':float(np.max(np.linalg.norm(c-pp[:,1:],axis=1))*1000),'center_shift_mean_mm':float(np.mean(np.linalg.norm(c-pp[:,1:],axis=1))*1000),'axis_ratio_min':float(np.min(np.sqrt(eig[:,1]/eig[:,0]))),'axis_ratio_max':float(np.max(np.sqrt(eig[:,1]/eig[:,0]))),'max_unit_det_error':float(np.max(abs(np.linalg.det(si)-1))),'adapter_observation_seconds':adaptSec})
 q=time.monotonic();subprocess.run(['node','arm-adapter.mjs'],cwd=D,check=True);fieldwall=time.monotonic()-q;ff=json.load(open(D/'field-candidates.json'));rows=[];best=None;meshSec=0.;rasterSec=0.;warpSec=0.
 for z in ff['proposals']:
  if time.monotonic()-start>=60:break
  if z['failed_brackets']>0:rows.append({'proposal':z['index'],'failed_brackets':z['failed_brackets']});continue
  q=time.monotonic();ring=np.asarray(z['points']);assert ring.shape==(13,16,3)
  assert np.max(abs(ring[:,:,0]-xi[:,None]))<1e-12
  raw=ring.copy();ring[:,:,1:]=c[:,None,:]+np.einsum('nij,nkj->nki',si,ring[:,:,1:]-pp[:,None,1:])
  warp=time.monotonic()-q;warpSec+=warp;q=time.monotonic()
  phi=np.arange(16)*2*np.pi/16
  for side,cut in enumerate(o.cuts):
   a=np.clip(np.abs(xi-cut)/.018,0,1);a=a*a*(3-2*a);ring[:,:,1:]=ring[:,:,1:]*a[:,None,None]+o.cuff_sample(side,phi)[None,:,:]*(1-a[:,None,None])
  P,F,cu,order=o.make(ring);mesh=time.monotonic()-q;meshSec+=mesh;q=time.monotonic();cost,iou,rt=o.train_score(P,F);sec=time.monotonic()-q;rasterSec+=sec
  row={'proposal':z['index'],'alpha':z['alpha'],'offset_m':z['offset'],'field_ms':z['field_ms'],'warp_seconds':warp,'mesh_seconds':mesh,'raster_seconds':sec,'training_mean_contour_px':cost,'training_mean_IoU':iou,'train':rt,'max_mapped_displacement_mm':float(np.max(np.linalg.norm(ring-raw,axis=2))*1000)}
  rows.append(row);key=(cost,-iou,z['index'])
  if best is None or key<best[0]:best=(key,P,F,cu,order,ring,row)
 assert best is not None;key,P,F,cu,order,ring,row=best;W=o.weights(P,cu,order)
 np.savez_compressed(D/'D-geometry.npz',P=P,F=F,W=W,cuff0=cu[0],cuff1=cu[1],order0=order[0],order1=order[1],rings=ring)
 ad=json.load(open(D/'adapter-private.json'));a={k:v for k,v in ad.items() if k not in ['x','fit_center','Q','S','xi','centers','stretches','base_centers']}
 rec={'scope':'Exact original C canonical arm field and scalar proposals plus fixed source-visible center/SPD unit-determinant ellipse composition, observe-only. A different support-dual representation and axial search.','proposal_count':len(rows),'total_wall_seconds':time.monotonic()-start,'existing_native_field_total_compute_seconds':ff['seconds'],'node_field_call_wall_seconds':fieldwall,'mesh_assembly_seconds':meshSec,'raster_seconds':rasterSec,'adapter_application_seconds':warpSec,'adapter':a,'all_proposals':rows,'chosen':row,'actual_low':m.quality(P,F),'original_armBlend':ff['original_armBlend'],'original_wristExtension':ff['original_wristExtension'],'source_matched_prior_scale':ff['prior_scale'],'geometry_sha':sha(D/'D-geometry.npz'),'adapter_private_sha':sha(D/'adapter-private.json')}
 save(D/'fit-receipt.json',rec);print({k:v for k,v in rec.items()if k!='all_proposals'},flush=True)
if __name__=='__main__':main()
