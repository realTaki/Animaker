"""Only serialization recovery of already written source acquisition, after NumPy bool JSON error.
No change to source observation images, original protocol or fitter. Recompute true visibility qualification from exact saved actual native P, verify existing RGB bytes/pixels and encode built-in bool.
"""
from ear_model import *
from fit import load_cache,image
from acquire import hashfile,TARGETS
import subprocess
if __name__=='__main__':
 subprocess.run(['sha256sum','-c','protocol.sha256'],cwd=D,check=True)
 public=D/'train';private=D/'private-eval';assert not (public/'lock.json').exists()and(private/'truth.json').exists()
 m=load_cache(public/'neutral-native-rig.npz');truth=json.loads((private/'truth.json').read_text());cs={y:cache(m,y,TRAIN_N)for y in TRAIN};ns={y:image(public/f'neutral-{y:+d}.png')for y in TRAIN};pn=pos(m,ZERO)
 for y in TRAIN:assert np.array_equal(ns[y],render(m,pn,cs[y])[0])
 rows={}
 for opaque,tr in truth.items():
  v=np.asarray(tr['actualNativeOffsets']);p=np.load(private/f'{opaque}-ear-native-P.npy');assert np.array_equal(p,pos(m,v))
  eligible=bool(np.isfinite(v).all()and np.all((v>=LO)&(v<=HI))and tr['actualEarRMSMotionMM']>=1)
  actual={}
  for y in TRAIN:
   fn=public/f'{opaque}-{y:+d}.png';a=image(fn);b,vis=render(m,p,cs[y]);assert np.array_equal(a,b)
   n=int(masks(a,ns[y])[1].sum());actual[str(y)]={'path':fn.name,'sha':hashfile(fn),'ordinaryChangedPixels':n};eligible=bool(eligible and n>=100 and vis.sum()>=500)
  rows[opaque]={'eligible':eligible,'ordinaryTrainViews':actual,'sourceInsideAAndMotionAndTrueVisibilityPass':eligible}
 lock={'sourceNativeRigSHA':hashfile(public/'neutral-native-rig.npz'),'observations':rows,'neutral':{str(y):hashfile(public/f'neutral-{y:+d}.png')for y in TRAIN},'eligibleCount':sum(r['eligible']for r in rows.values()),'truthSHA':hashfile(private/'truth.json'),'sourceSHA':json.loads((D/'source-rig-qualification.json').read_text())['actualOriginalPCSourceFBXSHA'],'targetClipRosterNotAssignedInFit':True}
 write_json(public/'lock.json',lock)
 write_json(D/'acquisition-serialization-recovery.json',{'originalProtocolSHA':hashfile(D/'protocol.md'),'originalAcquireSHA':hashfile(D/'acquire.py'),'error':'np.bool_ in eligibility causes JSON TypeError after all14 PNG, native neutral cache, private6 P and truth saved','repair':'Separate source-side lock-only recovery; no source image or P file changed, equal exact pixels verified, built-in bool cast only, no fitting or decision rule changes.','recoveryCodeSHA':hashfile(D/'recover_acquisition_lock.py'),'sourceLockSHA':hashfile(public/'lock.json'),'eligibleCount':lock['eligibleCount']})
 print('source qualification',lock['eligibleCount'],'/',len(rows),'actual source prelock',hashfile(public/'lock.json'))
 print({k:[r['eligible'],[o['ordinaryChangedPixels']for o in r['ordinaryTrainViews'].values()]]for k,r in rows.items()})
 if lock['eligibleCount']<4:raise SystemExit('SOURCE QUALIFICATION FAILED, NO FIT')
