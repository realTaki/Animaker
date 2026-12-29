"""Source reader only: acquire real author rotation-only states; export ordinary RGB observations plus neutral rig cache; truth kept private."""
from ear_model import *
TARGETS=('CE01_jito.anim','CE02_smile.anim','CE05_pien.anim','CE06_sick.anim','CE07_ikisugi.anim','CE14_melt.anim')
def hashfile(p):return sha(Path(p).read_bytes())
if __name__=='__main__':
 assert (D/'protocol.sha256').exists()
 # Script and prospective prereg must match exact pre-acquisition seal.
 import subprocess
 subprocess.run(['sha256sum','-c','protocol.sha256'],cwd=D,check=True)
 m,clips=load_model()
 assert m['srcSHA']==json.loads((D/'source-rig-qualification.json').read_text())['actualOriginalPCSourceFBXSHA']
 public=D/'train';public.mkdir(exist_ok=False);private=D/'private-eval';private.mkdir(exist_ok=False)
 mr={k:m[k]for k in ('B','parents','L','J','W','hostP','hostF','hostUV','hostMAT')}
 mr.update(earP=m['ear']['P'],earT=m['ear']['T'],earUV=m['ear']['TU'],names=np.array(m['names']),neutral=np.array([m['neu'][k]for k in NAMES]),texture0=m['tex'][0],texture1=m['tex'][1])
 np.savez_compressed(public/'neutral-native-rig.npz',**mr)
 cs={y:cache(m,y,TRAIN_N)for y in TRAIN};pn=pos(m,ZERO);ns={}
 for y in TRAIN:
  ns[y]=render(m,pn,cs[y])[0];Image.fromarray(ns[y]).save(public/f'neutral-{y:+d}.png')
 rng=np.random.default_rng(10947);names=tuple(np.array(TARGETS)[rng.permutation(len(TARGETS))]);rows={};truth={}
 for i,k in enumerate(names,1):
  opaque=f'obs{i:02d}';v=offsets(m,parse_rotation_clip(clips[k]));p=pos(m,v);moved=float(np.sqrt(np.mean(np.sum((p-pn)**2,axis=1)))*1000)
  actual={};eligible=bool(np.isfinite(v).all()and np.all((v>=LO)&(v<=HI))and moved>=1)
  for y in TRAIN:
   a,vis=render(m,p,cs[y]);n=int(masks(a,ns[y])[1].sum());fn=public/f'{opaque}-{y:+d}.png';Image.fromarray(a).save(fn);actual[str(y)]={'path':fn.name,'sha':hashfile(fn),'ordinaryChangedPixels':n}
   eligible &= n>=100 and vis.sum()>=500
  truth[opaque]={'actualAuthorClip':k,'clipSHA':sha(clips[k]),'actualNativeOffsets':v.tolist(),'actualEarRMSMotionMM':moved}
  np.save(private/f'{opaque}-ear-native-P.npy',p)
  rows[opaque]={'eligible':eligible,'ordinaryTrainViews':actual,'sourceInsideAAndMotionAndTrueVisibilityPass':eligible}
 lock={'sourceNativeRigSHA':hashfile(public/'neutral-native-rig.npz'),'observations':rows,'neutral':{str(y):hashfile(public/f'neutral-{y:+d}.png')for y in TRAIN},'eligibleCount':sum(r['eligible']for r in rows.values()),'truthSHA':None,'sourceSHA':m['srcSHA'],'targetClipRosterNotAssignedInFit':True}
 write_json(private/'truth.json',truth);lock['truthSHA']=hashfile(private/'truth.json');write_json(public/'lock.json',lock)
 print('source qualification',lock['eligibleCount'],'/',len(rows),'actual source prelock',hashfile(public/'lock.json'))
 print({k:[r['eligible'],[o['ordinaryChangedPixels']for o in r['ordinaryTrainViews'].values()]]for k,r in rows.items()})
 if lock['eligibleCount']<4:raise SystemExit('SOURCE QUALIFICATION FAILED, NO FIT')
