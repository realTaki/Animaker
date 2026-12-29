"""Fitter accepts only sanitized neutral+allowed basis arrays, binary training masks, measured source sections/config. No native target or source loader."""
from pathlib import Path
import json,hashlib,time
import numpy as np
from raster import mask,sections,compare
D=Path(__file__).parent
S=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def fit(arm,x,obs,ref,c):
 P,F=x['P'],x['F'][x['leftROI']];basis=x['allowedBasis'];seen={};rows=[];start=time.perf_counter();cpu=time.process_time()
 def run(q):
    q=tuple(round(float(v),8)for v in q)
    if q in seen:return
    assert len(rows)<c['forwardProposalBudgetPerArm'] and all(lo<=v<=hi for v,(lo,hi)in zip(q,c['bounds']))
    st=time.perf_counter();pc=P+np.einsum('i,ijk->jk',q,basis);parts={}
    for cam in c['trainingCameras']:
       k=cam['id'];m=mask(pc,F,c,cam);sec=sections(m,c,cam);parts[k]=compare(ref[k].astype(bool),m,obs['views'][k]['actualSourceObservedSectionsM'],sec)
    loss=float(np.mean([v['objectiveMm']for v in parts.values()]));row={'coefficients':q,'objectiveMm':loss,'trainingViews':parts,'actualProposalWallSeconds':time.perf_counter()-st};seen[q]=row;rows.append(row)
 def best():return min(rows,key=lambda x:(x['objectiveMm'],sum(abs(v)for v in x['coefficients'][1:]),x['coefficients']))
 def refine(dim,step,count):
    q=best()['coefficients'];lo,hi=c['bounds'][dim];choices=sorted(np.arange(lo,hi+step/2,step),key=lambda x:(abs(x-q[dim]),x));n=0
    for v in choices:
       r=list(q);r[dim]=float(v);t=tuple(round(z,8)for z in r)
       if t in seen:continue
       run(r);n+=1
       if n==count:break
    assert n==count
 if arm=='A':
    for s in np.linspace(0,2,33):run([s,0,0])
 else:
    for s in np.linspace(0,2,9):run([s,0,0])
    h=best()['coefficients'][0]
    for u in (0,.5,1):
       for v in (0,.5,1):
          if u or v:run([h,u,v])
    refine(0,.0625,4);refine(1,.125,4);refine(2,.125,4);refine(0,.015625,4)
 assert len(rows)==33 and len(seen)==33
 b=best();q=b['coefficients'];return {'actualUniqueForwardEvaluations':len(rows),'actualAllProposals':rows,'best':b,'actualFitWallSeconds':time.perf_counter()-start,'actualFitCPUSeconds':time.process_time()-cpu,'actualFitWithin60s':time.perf_counter()-start<=c['maxFitWallSecondsPerArm']}
if __name__=='__main__':
 # Does not import source loader, read a native GLB, target P/I, or held data.
 cfg=json.load(open(D/'config.json'));x=np.load(D/'allowed/basis.npz');o=json.load(open(D/'allowed/training-observations.json'));r=np.load(D/'allowed/training-masks.npz')
 assert set(x.files)=={'P','F','allowedBasis','leftROI','leftMask','wholeFootMask'} and x['allowedBasis'].shape==(3,8421,3)
 assert o['actualTrainingMaskFileSHA256']==S(D/'allowed/training-masks.npz')
 result={}
 for a in ('A','B'):
   result[a]=fit(a,x,o,r,cfg);print(a,result[a]['best'],result[a]['actualFitWallSeconds'],flush=True)
 (D/'fit-result.json').write_text(json.dumps({'scope':'Actual sanitized original neutral+only3 permitted native local basis arrays, two fixed actual observed silhouette masks/section endpoint intervals. No withheld source full P or source loader or held labels. 33 unique actual proposals each, A competent exhaustive scalar, B coarse joint correction plus bounded refinement.','actualAllowedBasisSHA256':S(D/'allowed/basis.npz'),'actualTrainingObservationsSHA256':S(D/'allowed/training-observations.json'),'actualTrainingMasksSHA256':S(D/'allowed/training-masks.npz'),'arms':result},indent=2,allow_nan=False)+'\n')
