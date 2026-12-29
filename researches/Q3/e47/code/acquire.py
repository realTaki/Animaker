"""Actual source-only original author long/short acquisition. Target true native P private; fitter ordinary isolated images only."""
from model import *
from donor_probe import mesh_data
import subprocess
if __name__=='__main__':
 subprocess.run(['sha256sum','-c','protocol.sha256'],cwd=D,check=True)
 raw,tx=source();m,meta=neutral(raw,tx);qual=json.loads((D/'source-qualification.json').read_text())
 assert ah(m['P'])==qual['sourceNeutralGeometrySHA']and ah(m['T'])==qual['sourceNativeTopologySHA']
 for k,v in meta['actualSourceSparseMetadataOnly'].items():assert v['all100']and v['all47']and v['rowSHA']==qual['sourceSelectedActualAuthorLengthMetadata'][k]['sourceSparseRowSHA']
 # Source evaluator acquisition-only actual selected author native delta. No target values written into fitter cache.
 actual=mesh_data(raw)['Hair_ahoge'];assert np.array_equal(actual['P'],m['P'])and np.array_equal(actual['T'],m['T'])and np.array_equal(actual['TU'],m['UV'])
 pub=D/'observations';priv=D/'truth-private';pub.mkdir(exist_ok=False);priv.mkdir(exist_ok=False);np.savez_compressed(pub/'neutral-known-private.npz',**m)
 neu={}
 for y in TRAIN:
  im,h=draw_isolated(m,m['P'],y,NTRAIN);fn=pub/f'neutral-{y}.png';Image.fromarray(im).save(fn);neu[y]=im
 rng=np.random.default_rng(84239);rows={};truth={};root=int(np.flatnonzero(m['stations']==0)[0])
 for j,key in enumerate(np.array(KEYS)[rng.permutation(2)],1):
  name=f'obs{j:02d}';key=str(key);d=actual['shapes'][key];p=m['P']+d
  drift=float(np.linalg.norm(d[root])*1000);moved=float(np.linalg.norm(d,axis=1).max()*1000);np.save(priv/f'{name}-native-P.npy',p)
  q={};elig=bool(np.isfinite(p).all()and drift<=2 and moved>=1)
  for y in TRAIN:
   a,h=draw_isolated(m,p,y,NTRAIN);fn=pub/f'{name}-{y}.png';Image.fromarray(a).save(fn)
   fg=mask(a);clip=bool(fg[:3].any()or fg[-3:].any()or fg[:,:3].any()or fg[:,-3:].any());ch=int((fg^mask(neu[y])).sum())
   # Source actual ordinary RGB silhouette derived by isolation; source owner pixels verified ordinary background.
   assert np.array_equal(fg,h)
   q[str(y)]={'path':fn.name,'SHA':hfile(fn),'ordinaryForegroundPixels':int(fg.sum()),'ordinarySilhouetteChangedPixels':ch,'foregroundBorderClipping':clip}
   elig=bool(elig and not clip and fg.sum()>=50)
  elig=bool(elig and sum(v['ordinarySilhouetteChangedPixels']for v in q.values())>=60 and all(v['ordinarySilhouetteChangedPixels']>=5 for v in q.values()))
  rows[name]={'eligible':elig,'actualTrainViews':q};truth[name]={'actualSourceAuthoredChannel':key,'actualOriginalRootDriftMM':drift,'actualSourceNativeMaxMotionMM':moved,'actualSourceNativeDeltaSHA':ah(d),'actualSourceNativeTargetPSHA':hfile(priv/f'{name}-native-P.npy'),'eligible':elig}
 wr(priv/'truth.json',truth)
 lock={'actualSourceOriginalFBXSHA':sha(raw),'actualSourceTextureSHA':sha(tx),'sourceOriginalArchiveSHA':hfile(Z),'actualNeutralAttributeHash':{k:ah(m[k])for k in ('P','T','UV','stations','C')},'nativeSourceMetadata':meta,'privateNeutralSourceCacheSHA':hfile(pub/'neutral-known-private.npz'),'privateSourceTruthSHA':hfile(priv/'truth.json'),'actualNeutralRGBSHA':{str(y):hfile(pub/f'neutral-{y}.png')for y in TRAIN},'actualOpaqueObservations':rows,'eligibleCount':sum(v['eligible']for v in rows.values()),'sourceProtocolSHA':hfile(D/'protocol.md'),'targetTruePAndAuthoredLabelNotInFit':True}
 wr(pub/'lock.json',lock);print('Source qualification',lock['eligibleCount'],'/2','lock SHA',hfile(pub/'lock.json'));print({k:{'eligible':v['eligible'],'ordinary changes':[w['ordinarySilhouetteChangedPixels']for w in v['actualTrainViews'].values()]}for k,v in rows.items()})
 if not lock['eligibleCount']:raise SystemExit('SOURCE FIXED-ROOT OBSERVATION QUALIFICATION STOP; no candidates')
