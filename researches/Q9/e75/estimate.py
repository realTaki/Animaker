"""Fit receives only sanitized actual rounded material observations and same neutral source prior; no source model reader or pivot read."""
from pathlib import Path
import numpy as np,json
D=Path(__file__).resolve().parent
GROUPS=['pelvis','thigh_l']
def rigid(P,Q):
 pm=P.mean(0);qm=Q.mean(0);u,_,v=np.linalg.svd((P-pm).T@(Q-qm));R=v.T@np.diag([1,1,np.linalg.det(v.T@u.T)])@u.T;t=qm-R@pm;assert np.linalg.det(R)>0;err=np.linalg.norm(P@R.T+t-Q,axis=1);return R,t,err
def rel(rec):
 ans=[]
 for name in GROUPS:
    p=np.asarray(rec['groups'][name]['rest_xyz']);q=np.asarray(rec['groups'][name]['posed_xyz_rounded']);assert len(p)==len(q)>=3;R,t,err=rigid(p,q);ans.append((R,t,err))
 (a,p,_),(b,q,_)=ans;return np.eye(3)-a.T@b,a.T@(q-p),ans
def solve(r,prior):
 pairs=[rel(x)for x in r];M=np.vstack([x[0]for x in pairs]);y=np.concatenate([x[1]for x in pairs]);u,s,v=np.linalg.svd(M,full_matrices=False);rank=int((s>=.1).sum());assert rank>=2;cond=float(s[0]/s[rank-1]);use=v[:rank].T@((u[:,:rank].T@(y-M@prior))/s[:rank]);p=prior+use
 return {'conditional_or_unique_pivot_xyz_m':p.tolist(),'rank':rank,'singular_values':s.tolist(),'condition_of_qualified_subspace':cond,'unique_pivot_qualified':bool(rank==3 and cond<=20),'null_axis':v[-1].tolist()if rank==2 else None,'equation_residual_RMS_mm':float(np.sqrt(np.mean((M@p-y)**2))*1000),'native_rigid_fit_max_mm':float(max(max(x[2])for pair in pairs for x in pair[2])*1000),'total_actual_posed_material_observations':sum(len(z['groups'][k]['posed_xyz_rounded'])for z in r for k in GROUPS)}
def main():
 data=json.loads((D/'private-training-observations.json').read_text());prior=np.asarray(data['common_derived_neutral_group_prior']);r={a:solve(rows,prior)for a,rows in data['arms'].items()};assert r['A']['total_actual_posed_material_observations']==r['B']['total_actual_posed_material_observations']==18
 (D/'private-estimated-pivots.json').write_text(json.dumps({'scope':'source-geometry-derived shared prior; A rank2 conditional representative not unique, B unique only if actual 3-axis rank/conditioning qualification','arms':r},indent=2)+'\n')
if __name__=='__main__':main()
