"""Observed sparse widths and private frozen developer residual library only. No source mesh reader."""
from pathlib import Path
import argparse,hashlib,json,time
import numpy as np
from scipy.interpolate import PchipInterpolator
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,d):Path(p).write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
def main(dev,target,out):
 D=Path(dev);Q=Path(target);O=Path(out);O.mkdir(parents=True,exist_ok=True)
 d=json.loads((D/'development-receipt.json').read_text());q=json.loads((Q/'qualification-receipt.json').read_text());assert d['qualified'] and q['qualified'] and not q['actual_hidden_target_widths_evaluated'];assert sha(D/'private-library.npz')==d['private_library_sha256'] and sha(Q/'private-observations.json')==q['private_observations_sha256'] and sha(D/'development-receipt.json')==q['development_library_seal_sha256']
 reg=np.load(D/'private-library.npz');grid=reg['grid'];families=sorted(k for k in reg.files if k!='grid');packet=json.loads((Q/'private-observations.json').read_text());rows=[];outputs=[]
 for z in packet:
  t=np.asarray(z['arc_t_all']);ix=np.asarray(z['observed_rows']);w=np.asarray(z['observed_width_mm']);assert len(ix)==len(w)==6 and ix[0]==0 and ix[-1]==len(t)-1 and np.min(np.diff(ix))>0 and np.min(w)>0
  start=time.monotonic();A=PchipInterpolator(t[ix],w,extrapolate=False)(t);dtA=time.monotonic()-start
  start=time.monotonic();rc=z['root_class_observed'];choices=[k for k in families if k.startswith(rc+'-')]if rc!='intermediate'else families
  line=(1-t)*w[0]+t*w[-1];gline=(1-grid)*w[0]+grid*w[-1];candidates=[]
  for fam in choices:
   p=np.interp(t,grid,reg[fam]);g=reg[fam];inter=ix[1:-1];d0=p[inter];target_res=w[1:-1]-line[inter];den=float(d0@d0);raw=float(d0@target_res/den)if den>1e-15 else 0.
   bounds=[2.5*w.max()]
   if np.any(p<0):bounds.append(float(np.min(line[p<0]/(-p[p<0]))))
   if np.any(g<0):bounds.append(float(np.min(gline[g<0]/(-g[g<0]))))
   cap=max(0.,min(bounds));amp=float(np.clip(raw,0,cap));y=line+amp*p
   assert y.min()>=-1e-9
   y=np.maximum(y,0);y[[0,-1]]=w[[0,-1]];err=float(np.sum((y[inter]-w[1:-1])**2))
   candidates.append((err,fam,amp,raw,cap,y))
  if not candidates:
   rows.append({'source':z['source'],'owner':z['owner'],'abstain':True});continue
  err,fam,amp,raw,cap,B=min(candidates,key=lambda x:(x[0],x[1]));dtB=time.monotonic()-start
  assert np.all(np.isfinite(A)) and min(A)>=-1e-9 and np.max(abs(A[ix]-w))<1e-9 and np.max(abs(B[[0,-1]]-w[[0,-1]]))<1e-9
  A=np.maximum(A,0);A[[0,-1]]=w[[0,-1]]
  row={'source':z['source'],'owner':z['owner'],'abstain':False,'observed_root_class':rc,'eligible_family_count':len(choices),'selected_family':fam,'amplitude_clipped':abs(amp-raw)>1e-9,'A_train_MAE_mm':float(np.mean(abs(A[ix]-w))),'B_train_MAE_mm':float(np.mean(abs(B[ix]-w))),'A_editable_continuous_count':6,'B_editable_continuous_count':3,'B_discrete_family_count':1,'actual_A_seconds':dtA,'actual_B_seconds':dtB}
  rows.append(row);outputs.append({'source':z['source'],'owner':z['owner'],'A':A.tolist(),'B':B.tolist(),'B_private_amplitude':amp})
 dump(O/'private-predictions.json',outputs);dump(O/'candidate-receipt.json',{'source_development_library_sha256':d['private_library_sha256'],'target_observed_input_sha256':q['private_observations_sha256'],'private_prediction_sha256':sha(O/'private-predictions.json'),'target_native_geometry_or_hidden_widths_read':False,'rows':rows,'complete_candidates':len(outputs)})
 print(rows,flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('dev');p.add_argument('target');p.add_argument('out');a=p.parse_args();main(a.dev,a.target,a.out)
