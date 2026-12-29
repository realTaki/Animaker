"""Actual round-off bound diagnostic only. No candidate source W estimation."""
from qualify import *
def main():
 g,i,p,at,skin,names,J,W,W0,ids,P,F,first,ix,gr,rep,raw,conf=source();M=np.stack([matrices(g,skin,ids,c,f)for c,f in TRAIN]);A=design(M,np.c_[P[rep],np.ones(len(rep))]);s=np.linalg.svd(A@N,compute_uv=False);Q=np.stack([g.parts(only=[OWNER],clip=c,time=f*g.clip_length(c))[0].points[rep]for c,f in TRAIN],1).reshape(len(rep),-1);r=np.linalg.norm(np.round(Q/STEP)*STEP-Q,axis=1);bound=r/s[:,-1];mn=W0[rep][:,ids].min(1)
 out={'scope':'source-only actual native coordinate rounding error norm and inverse perturbation upper bound; not fitted weight change or inferred clipping; true source W values aggregate boundary metadata only','actual_real_rounded_observation_L2_error_mm_quantiles':np.quantile(r*1000,[0,.1,.5,.9,1]).tolist(),'actual_source_inverse_W_L2_error_upper_bound_quantiles':np.quantile(bound,[0,.1,.5,.9,1]).tolist(),'actual_rows_bound_exceeds_hidden_min_true_weight':int((bound>=mn).sum()),'note':'upper bound means crossing is feasible under measured precision, not guaranteed; actual A/B fits not run'}
 (D/'source-noise-qualification.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
if __name__=='__main__':main()
