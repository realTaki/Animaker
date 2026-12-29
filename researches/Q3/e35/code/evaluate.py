"""Independent held native projected UV-V evaluator (never invoked before prediction freeze)."""
import argparse,time,io,hashlib,json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from scipy.ndimage import distance_transform_edt
from source_capture import native,capture,Camera,S
from camera_roster import HELD
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def linear(x):
 x=np.asarray(x,float);return np.where(x<=.04045,x/12.92,((x+.055)/1.055)**2.4)
def stats(x):
 x=np.asarray(x)
 if not len(x):return {'n':0,'mean_deg':None,'median_deg':None,'p90_deg':None,'within15_fraction':None}
 return {'n':len(x),'mean_deg':float(x.mean()),'median_deg':float(np.median(x)),'p90_deg':float(np.percentile(x,90)),'within15_fraction':float((x<=15).mean())}
def axis_err(p,t):
 # independently compute signedless geodesic direction distance; acos(abs dot)
 return np.rad2deg(np.arccos(np.clip(np.abs(np.cos(p-t)),0,1)))
def png_bytes(x):
 f=io.BytesIO();Image.fromarray(x).save(f,format='PNG');return f.getvalue()
def main(source,observed,pred,out):
 t=time.monotonic();D=Path(observed);PRED=Path(pred);O=Path(out);O.mkdir(parents=True,exist_ok=True)
 r=json.loads((D/'receipt.json').read_text());pr=json.loads((PRED/'receipt.json').read_text());assert pr['source_observation_receipt_sha256']==sha(D/'receipt.json') and pr['held_input_geometry_or_UV_used'] is False
 P,F,U,L,M,atlas,center,span=native(source)
 # Exact actual native source UV differential per visible triangle, computed AFTER estimator freeze.
 E=U[F[:,1:]]-U[F[:,0,None]];dP=P[F[:,1:]]-P[F[:,0,None]];cond=np.linalg.cond(E);rank=np.linalg.matrix_rank(E);ok=(rank==2)&np.isfinite(cond)&(cond<=50);V=np.zeros((len(F),3));V[ok]=np.linalg.solve(E[ok],dP[ok])[:,1,:];vn=np.linalg.norm(V,axis=1);ok&=np.isfinite(vn)&(vn>1e-12)
 rows=[];groups={g:{'A':[],'B':[]}for g in ['matched','lattice','dist10_16','dist16_24','dist24plus','bright_top25','other_luminance','A_only','B_only']};cnttruth=0;cntsafe=0;cntA=0;cntB=0;cntmatch=0
 for i,(yaw,pitch)in enumerate(HELD):
  cam=Camera(center,span,yaw,pitch,size=(S,S));rgb,own,h=capture(P,F,U,L,M,atlas,cam,True);pf=D/f'v{i}-rgb.png';pm=D/f'v{i}-owners.png';assert np.array_equal(rgb,np.array(Image.open(pf))) and np.array_equal(own,np.array(Image.open(pm)))
  # exact source renderer output also verified against observed PNG bytes
  exact_rgb=hashlib.sha256(png_bytes(rgb)).hexdigest()==r['views'][i]['rgb_sha256']==sha(pf)
  exact_mask=hashlib.sha256(png_bytes(own)).hexdigest()==r['views'][i]['mask_sha256']==sha(pm)
  assert exact_rgb and exact_mask
  ff=PRED/f'v{i}-prediction.npz';assert sha(ff)==pr['per_view'][i]['prediction_sha256'];z=np.load(ff);A=z['A'];B=z['B'];va=z['A_valid'];vb=z['B_valid'];safe=z['safe']
  distance=distance_transform_edt(np.pad(own==2,1))[1:-1,1:-1];assert np.array_equal(safe,distance>=10)
  # Independent actual source truth only visible selected face. Foreshortening cutoff.
  q=V@cam.axes.T;p=np.linalg.norm(q[:,:2],axis=1);good=ok&(p>=.30*vn)&(p>1e-12)&(L==2)
  valid=np.zeros(safe.shape,bool);valid[safe]=good[h[safe]]
  theta=np.full(safe.shape,np.nan);theta[valid]=np.mod(np.arctan2(-q[h[valid],1],q[h[valid],0]),np.pi)
  ma=valid&va;mb=valid&vb;both=ma&mb;cnttruth+=int(valid.sum());cntsafe+=int(safe.sum());cntA+=int(ma.sum());cntB+=int(mb.sum());cntmatch+=int(both.sum())
  errs={'A':np.full(safe.shape,np.nan),'B':np.full(safe.shape,np.nan)}
  errs['A'][ma]=axis_err(A[ma],theta[ma]);errs['B'][mb]=axis_err(B[mb],theta[mb])
  y,x=np.indices(safe.shape);lum=linear(rgb/255.)@np.array([.2126,.7152,.0722]);bright=(lum>=np.percentile(lum[safe],75))if safe.any()else np.zeros(safe.shape,bool)
  masks={'matched':both,'lattice':both&(x%4==2)&(y%4==2),'dist10_16':both&(distance<16),'dist16_24':both&(distance>=16)&(distance<24),'dist24plus':both&(distance>=24),'bright_top25':both&bright,'other_luminance':both&~bright,'A_only':ma&~mb,'B_only':mb&~ma}
  sr={}
  for name,mask in masks.items():
   arms=['A']if name=='A_only'else ['B']if name=='B_only'else ['A','B'];sr[name]={}
   for arm in arms:
    arr=errs[arm][mask];assert np.all(np.isfinite(arr));groups[name][arm].append(arr);sr[name][arm]=stats(arr)
  rows.append({'view':i,'yaw_pitch':[yaw,pitch],'exact_source_RGB_mask_png':True,'safe_px':int(safe.sum()),'native_truth_valid_px':int(valid.sum()),'A_valid_truth_px':int(ma.sum()),'B_valid_truth_px':int(mb.sum()),'matched_px':int(both.sum()),'A_abstain_truth_px':int((valid&~va).sum()),'B_abstain_truth_px':int((valid&~vb).sum()),'B_valid_truth_coverage':float(mb.sum()/valid.sum())if valid.any()else None,'groups':sr})
  np.savez_compressed(O/f'v{i}-private-errors.npz',truth_valid=valid,matched=both,A_error=errs['A'],B_error=errs['B'])
  print('held',i,yaw,pitch,'truth',valid.sum(),'matched',both.sum(),'A/B',sr['matched'],flush=True)
 pooled={key:{arm:stats(np.concatenate(vals)) for arm,vals in d.items()if vals}for key,d in groups.items()}
 view_ok=[r0 for r0 in rows if r0['matched_px']>=20];macro={a:float(np.mean([r0['groups']['matched'][a]['mean_deg']for r0 in view_ok])) if view_ok else None for a in ('A','B')}
 qualification={'matched_ge800':cntmatch>=800,'at_least4_views40':sum(r0['matched_px']>=40 for r0 in rows)>=4,'single_owner_ge80':cntmatch>=80,'at_least2_views20':len(view_ok)>=2,'all_exact_rgb_and_mask_replay':all(r0['exact_source_RGB_mask_png']for r0 in rows)}
 allq=all(qualification.values());primary={}
 covB=cntB/cnttruth if cnttruth else 0.;covA=cntA/cnttruth if cnttruth else 0.
 if allq:
  a,b=pooled['matched']['A'],pooled['matched']['B']
  primary={'B_mean_relative15pct_and_absolute5deg':b['mean_deg']<=.85*a['mean_deg'] and a['mean_deg']-b['mean_deg']>=5,'B_median_le25':b['median_deg']<=25,'B_within15_fraction_gain_ge10pp':b['within15_fraction']>=a['within15_fraction']+.10,'B_view_macro_mean_relative10pct':macro['B']<=.9*macro['A'],'B_coverage_truth_ge15pct':covB>=.15}
 out={'source_sha256':r['source_sha256'],'source_replay_verified':True,'source_observed_receipt_sha256':sha(D/'receipt.json'),'candidate_receipt_sha256':sha(PRED/'receipt.json'),'actual_geometry_visible_face_UV_eval_only':True,'source_native_scene_T':len(F),'native_truth_valid_uv_face_count':int(ok.sum()),'selected_truth_valid_uv_face_count':int((ok&(L==2)).sum()),'safe_observed_px':cntsafe,'native_truth_valid_px':cnttruth,'A_valid_truth_px':cntA,'B_valid_truth_px':cntB,'A_valid_truth_coverage':covA,'B_valid_truth_coverage':covB,'shared_matched_px':cntmatch,'per_view':rows,'pooled_group_metrics':pooled,'view_macro_mean_deg':macro,'macro_included_views':len(view_ok),'held_qualification':{k:bool(v)for k,v in qualification.items()},'held_qualified':bool(allq),'primary_gates':{k:bool(v)for k,v in primary.items()},'scope_pass':bool(allq and primary and all(primary.values())),'elapsed_held_evaluation_s':time.monotonic()-t}
 (O/'result.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
 print({k:v for k,v in out.items()if k in ('shared_matched_px','A_valid_truth_coverage','B_valid_truth_coverage','pooled_group_metrics','view_macro_mean_deg','held_qualification','primary_gates','scope_pass','elapsed_held_evaluation_s')})
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('source');p.add_argument('observed');p.add_argument('pred');p.add_argument('out');a=p.parse_args();main(a.source,a.observed,a.pred,a.out)
