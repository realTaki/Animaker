"""Source-only actual author observation acquisition; invisible private labels and actual P. No candidate renders."""
from wardrobe import *
import subprocess
TARGETS=(('C02_jacket_OFF.anim','C_jacket_off'),('C03_legcover_OFF.anim','leg_cover_off'),('C04_sandal_OFF.anim','sandal_OFF'))
if __name__=='__main__':
 subprocess.run(['sha256sum','-c','protocol.sha256'],cwd=D,check=True)
 m=model();clips=source_clips();public=D/'observations';private=D/'truth-private';public.mkdir(exist_ok=False);private.mkdir(exist_ok=False)
 np.savez_compressed(public/'native-dictionary-private.npz',**m)
 neutral={}
 for y in TRAIN:
  a,h=render(m,m['clothesP'],y,NTRAIN);neutral[y]=a;Image.fromarray(a).save(public/f'neutral-{y}.png')
 rng=np.random.default_rng(71347);roster=[TARGETS[i]for i in rng.permutation(len(TARGETS))];truth={};rows={}
 for i,(k,key) in enumerate(roster,1):
  opaque=f'obs{i:02d}';idx=KEYS.index(key);value=source_curve_value(clips[k],key);assert value==100.,'expected actual source OFF author channel=100'
  state=np.zeros(3,dtype=int);state[idx]=1;p=points(m,state);active=np.linalg.norm(m['ds'][idx],axis=1)>1e-9;support=active[m['clothesF']].any(1);support_global=np.r_[np.zeros(len(m['bodyF']),bool),support]
  np.save(private/f'{opaque}-actual-clothes-P.npy',p)
  views={};motion=float(np.max(np.linalg.norm(p-m['clothesP'],axis=1))*1000)
  for y in TRAIN:
   a,h=render(m,p,y,NTRAIN);fn=public/f'{opaque}-{y}.png';Image.fromarray(a).save(fn)
   x=changed(a,neutral[y]);s=mask(a);trues=(h>=0)&support_global[np.maximum(h,0)]
   views[str(y)]={'file':fn.name,'SHA':hfile(fn),'ordinaryChangeGT4':int(x.sum()),'actualOrdinarySilhouetteXORVsNeutral':int((s^mask(neutral[y])).sum()),'ordinarySilhouetteEdgePixels':edge_count(s),'ordinaryChangedCueEdgePixels':edge_count(x)}
   truth.setdefault(opaque,{'actualClipName':k,'clipSHA':sha(clips[k]),'nativeAuthorState':state.tolist(),'actualAuthorCurveValue':value,'activeNativeClothesVertices':int(active.sum()),'actualSupportAnyCornerTriangles':int(support.sum()),'actualNativeMaxMotionMM':motion,'trueSourceSupportVisibility':{}})['trueSourceSupportVisibility'][str(y)]=int(trues.sum())
  n=[v['ordinaryChangeGT4']for v in views.values()];eligible=bool(motion>=1 and sum(n)>=100 and min(n)>=20)
  rows[opaque]={'eligible':eligible,'actualOrdinaryTrainViews':views}
 wr(private/'actual-author-truth.json',truth)
 lock={'sourceNativeDictionarySHA':hfile(public/'native-dictionary-private.npz'),'sourcePrivateTruthSHA':hfile(private/'actual-author-truth.json'),'actualSourceNeutralRGBSHA':{str(y):hfile(public/f'neutral-{y}.png')for y in TRAIN},'actualObservations':rows,'eligibleCount':sum(v['eligible']for v in rows.values()),'sourceClipLabelsNotInFitter':True,'protocolSHA':hfile(D/'protocol.md')};wr(public/'lock.json',lock)
 print('actual source qualification',lock['eligibleCount'],'/3',hfile(public/'lock.json'),{k:[v['eligible'],[q['ordinaryChangeGT4']for q in v['actualOrdinaryTrainViews'].values()]]for k,v in rows.items()})
 if lock['eligibleCount']!=3:raise SystemExit('actual source qualification STOP; no fit')
