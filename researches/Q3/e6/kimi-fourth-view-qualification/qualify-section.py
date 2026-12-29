from pathlib import Path
import os
import json,sys,hashlib,time
import numpy as np
from scipy.optimize import least_squares
D=Path(__file__).resolve().parent;PRE=Path(os.environ['ANIMAKE_KIMI_PRIVATE_RUN']).resolve();sys.path.insert(0,str(PRE));from source import Camera,load,observe,sha
q=json.load(open(PRE/'train/packet.json'));cfg=q['camera'];S=cfg['size'];px=cfg['span_m']/S;angles=[180,135,90,112.5];axes=np.array([[np.cos(np.deg2rad(y)),-np.sin(np.deg2rad(y))]for y in angles]);old=[dict(np.load(PRE/'train'/f'view-{y}.npz'))for y in angles[:3]]
# No old held read. One fourth actual source-native observation in new private qualification.
d,target,_,_=load();c=Camera(cfg['center_m'],cfg['span_m'],angles[-1],0,size=(S,S));t=time.monotonic();obs=observe(d,target,c);wall=time.monotonic()-t;np.savez_compressed(D/'private-fourth-observation.npz',**obs)
def clip(poly,n,b):
 out=[]
 for x,y in zip(poly,np.roll(poly,-1,axis=0)):
  dx=x@n-b;dy=y@n-b
  if dx<=1e-12:out.append(x)
  if (dx<=0)!=(dy<=0):out.append(x+(y-x)*dx/(dx-dy))
 return np.array(out)
def section(lo,hi):
 P=np.array([[-.4,-.4],[.4,-.4],[.4,.4],[-.4,.4]])
 for n,a,b in zip(axes[:3],lo,hi):
  P=clip(P,n,b);P=clip(P,-n,-a)
  if len(P)<3:return None
 return P
def lens_support(p,angle):
 a,b=np.exp(p[:2]);u=np.array([np.cos(p[2]),np.sin(p[2])]);v=np.array([-u[1],u[0]]);A=abs(angle@u)*a;B=abs(angle@v)*b;t=np.clip(A/(2*np.maximum(B,1e-10)),0,1);return A*t+B*(1-t*t)
M=np.column_stack([axes[:3,0]**2,axes[:3,1]**2,2*axes[:3,0]*axes[:3,1]])
stats={};full={}
for i in q['ids']:
 masks=[x[f'isolated{i}']for x in old]+[obs[f'isolated{i}']];common=np.flatnonzero(np.logical_and.reduce([x.any(1)for x in masks[:3]]));rows=[]
 for y in common:
  allb=[np.flatnonzero(m[y])for m in masks]
  if not len(allb[-1]) or any(np.any(np.diff(a)>1)for a in allb):continue
  lo=(np.array([a.min()for a in allb])-S/2)*px;hi=(np.array([a.max()+1 for a in allb])-S/2)*px;w=(hi-lo)/2
  P=section(lo[:3],hi[:3]);assert P is not None;pred=P@axes[3];en=(pred.max()-pred.min())/2
  Qv=np.linalg.solve(M,w[:3]**2);Q=np.array([[Qv[0],Qv[2]],[Qv[2],Qv[1]]]);E,V=np.linalg.eigh(Q);ew=None;ea=None
  if E[0]>(.25*px)**2:
   ew=float(np.sqrt(axes[3]@Q@axes[3]));ea=float(np.sqrt(E[1]/E[0]))
  # deterministic width family fit, 3 source axes only, bounds in actual metric.
  errors=[];upper=max(w[:3])*2;lower=px*.5
  for th in [0,np.pi/4,np.pi/2,3*np.pi/4]:
   p0=np.r_[np.log(np.clip([max(w[:3]),min(w[:3])],lower*1.0001,upper*.9999)),th]
   sol=least_squares(lambda p:(lens_support(p,axes[:3])-w[:3])/px,p0,bounds=([np.log(lower),np.log(lower),-np.pi],[np.log(upper),np.log(upper),np.pi]),max_nfev=65,ftol=1e-8,gtol=1e-8,xtol=1e-8)
   rms=float(np.sqrt(np.mean(sol.fun**2)));pr=float(lens_support(sol.x,axes[3:])[0]/px);sv=np.linalg.svd(sol.jac,compute_uv=False);cond=float(sv[0]/max(sv[-1],1e-20));errors.append((rms,pr,cond,np.exp(sol.x[:2])))
  errors.sort(key=lambda z:z[0]);best=errors[0];near=[x for x in errors if x[0]<=best[0]+.1];spread=max(x[1]for x in near)-min(x[1]for x in near);validLens=best[0]<=.5 and spread<=.75
  rows.append({'row':int(y),'fourth_true_halfwidth_px':float(w[3]/px),'convex_pred_px':float(en/px),'ellipse_pred_px':ew/px if ew is not None else None,'ellipse_anisotropy':ea,'lens_pred_px':best[1]if validLens else None,'lens_pred_spread_px':float(spread),'lens_fit_rms_px':best[0],'lens_condition':best[2],'lens_anisotropy':float(max(best[3])/min(best[3]))})
 full[i]=rows
 def agg(key):
  r=[a for a in rows if a[key] is not None];a=np.array([x[key]-x['fourth_true_halfwidth_px']for x in r]);b=np.array([x['convex_pred_px']-x['fourth_true_halfwidth_px']for x in r]);return {'n':len(r),'fraction_of_fourth_rows':len(r)/len(rows),'MAE_px':float(abs(a).mean()),'mean_signed_error_px':float(a.mean()),'convex_MAE_same_rows_px':float(abs(b).mean()),'gain_px':float(abs(b).mean()-abs(a).mean()),'relative_gain':float((abs(b).mean()-abs(a).mean())/abs(b).mean())} if len(r)else {'n':0}
 paired=[x for x in rows if x['ellipse_pred_px'] is not None and x['lens_pred_px'] is not None];ep=float(np.mean([abs(x['ellipse_pred_px']-x['fourth_true_halfwidth_px'])for x in paired]))if paired else None;lp=float(np.mean([abs(x['lens_pred_px']-x['fourth_true_halfwidth_px'])for x in paired]))if paired else None
 stats[i]={'original_common_rows':len(common),'fourth_common_single_run_rows':len(rows),'fourth_fraction':len(rows)/len(common),'convex':agg('convex_pred_px'),'ellipse':agg('ellipse_pred_px'),'lens':agg('lens_pred_px'),'paired_family_rows':len(paired),'paired_ellipse_MAE_px':ep,'paired_lens_MAE_px':lp,'lens_spread_median_px':float(np.median([x['lens_pred_spread_px']for x in rows]))}
print(json.dumps(stats,indent=2),flush=True)
def passes(k):
 return all(z['fourth_fraction']>=.8 and z[k]['n']>=.7*z['fourth_common_single_run_rows'] and z[k]['MAE_px']<=.75 and z[k]['gain_px']>=.25 and z[k]['relative_gain']>=.15 for z in stats.values())
e,l=passes('ellipse'),passes('lens');ep=np.mean([x['paired_ellipse_MAE_px']for x in stats.values()]);lp=np.mean([x['paired_lens_MAE_px']for x in stats.values()]);selection=('lens'if l and ep-lp>=.15 and (ep-lp)/ep>=.10 else 'ellipse'if e else None)
(D/'private-width-tracks.json').write_text(json.dumps(full,indent=2));(D/'qualification-result.json').write_text(json.dumps({'scope':'source-only actual independent fourth mask and three-view width prediction. Fourth view can be future training; no candidate or old held. No true mesh/depth fit input.','actual_fourth_view_deg':112.5,'source_packet_sha256':sha(PRE/'train/packet.json'),'fourth_actual_observation_sha256':sha(D/'private-fourth-observation.npz'),'source_actual_observation_seconds':wall,'per_leaf':stats,'ellipse_gate':e,'lens_gate':l,'selected_family':selection,'paired_ellipse_MAE_px':float(ep),'paired_lens_MAE_px':float(lp)},indent=2))
print('selection',selection,'ellipse',e,'lens',l,flush=True)
