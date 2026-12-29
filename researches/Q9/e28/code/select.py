"""Deterministic native station subset selection only. No held native poses or scoring."""
from pathlib import Path
import numpy as np,json,hashlib,time
D=Path(__file__).resolve().parent
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def costs(z):
 s=z['arc_mm'];n=len(s);p=z['P_mm'];w=z['denseW'];u=z['UV_texel'];ang=z['face_turn_deg'];M=np.zeros((2,n,n,4))
 for i in range(n):
  for j in range(i+2,n):
   r=np.arange(i+1,j);t=((s[r]-s[i])/(s[j]-s[i]))[:,None]
   for k in [0,1]:
    interp=lambda x:(1-t)*x[k,i]+t*x[k,j]
    e=p[k,r]-interp(p);ew=w[k,r]-interp(w);eu=u[k,r]-interp(u)
    M[k,i,j]=[float(np.sum(e*e)),float(np.sum((3*np.abs(ew).sum(1))**2)),float(np.sum((.1*eu)**2)),float(np.sum((.08*ang[k,r])**2))]
 return M
def dp(cost,K):
 n=len(cost);D=np.full((K,n),np.inf);P=np.full((K,n),-1,int);D[0,0]=0
 for k in range(1,K):
  for j in range(k,n):
   # np.argmin first ascending predecessor; strict mathematical minimum of frozen floating costs
   a=np.arange(k-1,j);v=D[k-1,a]+cost[a,j];i0=int(np.argmin(v));D[k,j]=v[i0];P[k,j]=a[i0]
 assert np.isfinite(D[-1,-1]);seq=[n-1]
 for k in range(K-1,0,-1):seq.append(int(P[k,seq[-1]]))
 seq=np.asarray(seq[::-1],int);assert len(seq)==K and seq[0]==0 and seq[-1]==n-1 and np.all(np.diff(seq)>0)
 return seq,float(D[-1,-1])
def run():
 main=json.load(open(D/'qualification.json'));alt=json.load(open(D/'alternate-qualification.json'));assert main['actual_source_path_qualification'][0]['path']==33 and main['actual_source_path_qualification'][0]['passed'];assert not main['actual_source_path_qualification'][1]['passed'];assert alt['passed']and alt['actual_source_path_qualification'][0]['path']==64
 out=D/'candidate-private';out.mkdir(exist_ok=True);receipt=[]
 for path in [33,64]:
  p=D/f'source-private/path{path}-source.npz';z=np.load(p);K=int(z['K']);N=int(z['n']);assert len(z['arc_mm'])==N;start=time.monotonic();M=costs(z);compute=time.monotonic()-start;C=M.sum(-1)
  out0=[];out1=[];raw={};a0=time.monotonic()
  for k in [0,1]:
   ix,opt=dp(C[k],K);out0.append(ix)
  durationA=time.monotonic()-a0
  b0=time.monotonic();s,bo=dp(C.mean(0),K);out1=[s,s.copy()];durationB=time.monotonic()-b0
  vals={}
  for arm,rosters in [('A',out0),('B',out1)]:
   rr={}
   for k,ix in enumerate(rosters):
    for key in ['P_mm','original_P','J','W','UV','denseW','native_raw_source_index']:
     raw[f'{arm}_{k}_{key}']=z[key][k,ix].copy()
    raw[f'{arm}_{k}_roster']=ix.copy()
    t=M[k,ix[:-1],ix[1:]].sum(0)
    rr[str(k)]={'retained_K':len(ix),'endpoint_exact':int(ix[0])==0 and int(ix[-1])==N-1,'matched_original_raw_attributes':True,'side_objective_terms':dict(zip(['geometry_mm2','weight_scaled_mm2','UV_scaled_mm2','face_turn_scaled_mm2'],map(float,t))),'side_total_objective_mm2':float(t.sum()),'actual_omitted_face_turn_loss_deg_squared':float(z['face_turn_deg'][k,np.setdiff1d(np.arange(N),ix)]@z['face_turn_deg'][k,np.setdiff1d(np.arange(N),ix)])}
   vals[arm]={'sides':rr,'total_retained_station_instances':2*K,'rosters_identical':np.array_equal(rosters[0],rosters[1]),'roster_intersection_count':int(len(np.intersect1d(rosters[0],rosters[1]))),'roster_union_count':int(len(np.union1d(rosters[0],rosters[1]))),'A_B_decision_seconds':durationA if arm=='A'else durationB}
  f=out/f'path{path}-selection.npz';np.savez_compressed(f,**raw);r={'path':path,'N':N,'K_per_side':K,'source_attribute_sha256':sha(p),'actual_common_cost_construction_seconds':compute,'arms':vals,'A_to_B_actual_side_intersections':[int(len(np.intersect1d(out0[k],out1[k])))for k in [0,1]],'private_candidate_roster_attr_sha256':sha(f)};receipt.append(r);print(json.dumps(r,indent=2))
 (D/'selection-receipt.json').write_text(json.dumps(receipt,indent=2))
if __name__=='__main__':run()
