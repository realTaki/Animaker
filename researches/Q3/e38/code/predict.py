"""Same six measured input widths, no native source reader; deterministic adaptive beta search."""
from pathlib import Path
import hashlib,json,argparse,time,itertools
import numpy as np
from scipy.interpolate import PchipInterpolator
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,d):Path(p).write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
START=(.25,.5,1.,2.,3.5,5.,6.)
STEPS=(.5,.25,.125,.0625)
LIMIT=(.25,6.)
OFFSETS=tuple((i,j)for i in (-1,0,1)for j in (-1,0,1)if(i,j)!=(0,0))
def shape(t,p,q):
 t=np.asarray(t,float);b=np.zeros_like(t);ix=(t>0)&(t<1);u=p/(p+q)
 b[ix]=np.exp(p*(np.log(t[ix])-np.log(u))+q*(np.log1p(-t[ix])-np.log1p(-u)))
 return b
def solve(t,w):
 line=(1-t)*w[0]+t*w[-1];res=w[1:-1]-line[1:-1];scale=w.max();cap=2.5*scale;calls=[];unique=set()
 def obj(p,q):
  p=float(np.clip(p,*LIMIT));q=float(np.clip(q,*LIMIT));unique.add((p,q));v=shape(t[1:-1],p,q);den=float(v@v);raw=float(v@res/den)if den>1e-15 else 0.
  a=float(np.clip(raw,0,cap));sse=float(np.sum(((a*v-res)/scale)**2));calls.append((sse,p,q,a,raw));return calls[-1]
 def choose(xs):return min(xs,key=lambda z:(z[0],z[1],z[2]))
 seeds=sorted([obj(p,q)for p in START for q in START],key=lambda z:(z[0],z[1],z[2]))
 finals=[]
 for seed in seeds[:3]:
  cur=seed
  for step in STEPS:
   p,q=cur[1:3];cur=choose([cur]+[obj(p+dx*step,q+dy*step)for dx,dy in OFFSETS])
  finals.append(cur)
 best=choose(finals);assert len(calls)==145
 sse,p,q,a,raw=best
 return {'p':p,'q':q,'amplitude_mm':a,'normalized_interior_SSE':sse,'objective_calls':len(calls),'unique_pq':len(unique),'amplitude_clipped':abs(a-raw)>1e-9,'any_evaluated_amplitude_clipped':sum(abs(c[3]-c[4])>1e-9 for c in calls),'p_on_bound':p in LIMIT,'q_on_bound':q in LIMIT}
def main(qual,out):
 Q=Path(qual);O=Path(out);O.mkdir(parents=True,exist_ok=True)
 q=json.loads((Q/'qualification-receipt.json').read_text());src=Q/'private-selected-observations.json';assert q['qualified'] and not q['actual_hidden_target_widths_evaluated'] and sha(src)==q['private_selected_measured_packet_sha256']
 packet=json.loads(src.read_text());assert len(packet)==8;rows=[];pred=[]
 for z in packet:
  t=np.asarray(z['arc_t_all']);ix=np.asarray(z['observed_rows']);w=np.asarray(z['observed_width_mm']);assert len(ix)==len(w)==6 and ix[0]==0 and ix[-1]==len(t)-1 and np.min(np.diff(ix))>0 and np.min(w)>0
  st=time.monotonic();A=PchipInterpolator(t[ix],w,extrapolate=False)(t);dtA=time.monotonic()-st
  st=time.monotonic();sr=solve(t[ix],w);p,q0,amp=sr['p'],sr['q'],sr['amplitude_mm'];B=(1-t)*w[0]+t*w[-1]+amp*shape(t,p,q0);dtB=time.monotonic()-st
  assert np.all(np.isfinite(A)) and np.all(np.isfinite(B)) and min(A)>=-1e-9 and min(B)>=-1e-9 and np.max(abs(A[ix]-w))<1e-9 and np.max(abs(B[[0,-1]]-w[[0,-1]]))<1e-9
  A=np.maximum(A,0);B=np.maximum(B,0);A[[0,-1]]=B[[0,-1]]=w[[0,-1]]
  row={'source':z['source'],'owner':z['owner'],'A_train_MAE_mm':float(np.mean(abs(A[ix]-w))),'B_train_MAE_mm':float(np.mean(abs(B[ix]-w))),'A_editable_continuous_count':6,'B_editable_continuous_count':5,'B_actual_objective_calls':sr['objective_calls'],'B_unique_pq':sr['unique_pq'],'B_amplitude_clipped':sr['amplitude_clipped'],'B_any_evaluated_amplitude_clipped':sr['any_evaluated_amplitude_clipped'],'B_p_on_bound':sr['p_on_bound'],'B_q_on_bound':sr['q_on_bound'],'actual_A_seconds':dtA,'actual_B_seconds':dtB}
  rows.append(row);pred.append({'source':z['source'],'owner':z['owner'],'A':A.tolist(),'B':B.tolist(),'private_B_parameters':sr});print(row,flush=True)
 dump(O/'private-predictions.json',pred);dump(O/'candidate-receipt.json',{'target_observed_input_sha256':q['private_selected_measured_packet_sha256'],'private_prediction_sha256':sha(O/'private-predictions.json'),'target_native_geometry_or_hidden_widths_read':False,'rows':rows,'complete_candidates':len(pred)})
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('qualification');a.add_argument('out');x=a.parse_args();main(x.qualification,x.out)
