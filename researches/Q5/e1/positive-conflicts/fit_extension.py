"""Original Q5/e1 ellipsoid solve exactly; train native masks/non-cue coarse context only."""
from pathlib import Path
import sys,json,time,resource,subprocess
import numpy as np
D=Path(__file__).resolve().parent;E1=D/'source-staging/original-e1'
sys.path.insert(0,str(E1))
from fit import C,solve,sha,write
from two_sided_raster import raster
def context_depth(P,F,c):
 R=np.asarray(c['R']);t=np.asarray(c['target']);s=c['scale'];u=(P-t)@R.T
 x=np.c_[C['raster']/2+u[:,0]*s,C['raster']/2-u[:,1]*s,u[:,2]]
 return raster(x,F,(C['raster'],C['raster']),one_sided=False)[2]
def main():
 subprocess.run(['sha256sum','-c','run-lock.sha256'],cwd=D,check=True)
 start=time.monotonic();p=D/'prepared';rec=json.loads((p/'receipt.json').read_text());q=json.loads((D/'qualification.json').read_text())
 assert rec['sourceQualificationPass'] and q['sourceQualified'] and q['preparedReceiptSHA']==sha(p/'receipt.json')
 assert sha(p/'coarse-noncue-context.npz')==rec['coarseContextSHA']and sha(p/'native-fit-masks.npz')==rec['fitMaskSHA'] and rec['fitContainsNoGeneratedObservationOrCueGeometry']
 co=np.load(p/'coarse-noncue-context.npz',allow_pickle=False);P,F=co['P'],co['I'];labs=np.load(p/'native-fit-masks.npz',allow_pickle=False)['labels320'];cams=rec['nativeSourceFitCameras'];ds=[context_depth(P,F,c)for c in cams]
 assert labs.shape==(7,320,320)
 out=D/'candidate';out.mkdir(exist_ok=False);rows={}
 for k,lab in enumerate((3,4)):
  r=solve([a==lab for a in labs],ds,cams,f'GirlA-side-ID-{lab}',k);rows[str(lab)]=r
  print(lab,'initial→final',r['initial_loss'],r['final_loss'],'nfev',r['nfev'],'success',r['optimization_success'],'seconds',r['seconds'],flush=True)
 write(out/'candidates.json',{'rows':rows,'sourcePreparedReceiptSHA':sha(p/'receipt.json'),'actualContextSHA':rec['coarseContextSHA'],'actualNativeFitMaskSHA':rec['fitMaskSHA'],'sourceNoGeneratedOrHeldDataUsed':True,'elapsedS':time.monotonic()-start,'processMaxRSSKiB':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})
 write(out/'freeze.json',{'candidateSHA':sha(out/'candidates.json'),'runLockSHA':sha(D/'run-lock.sha256'),'sourceQualificationSHA':sha(D/'qualification.json'),'actualSourcePreparedReceiptSHA':sha(p/'receipt.json'),'fitReadNoAIOrHeldSourceLabelPacket':True,'sourceCueGeometryNeverOpenedByFit':True})
if __name__=='__main__':main()
