"""Actual creator-native identity endpoints; only this and evaluator open true targets.
Fitter observes only saved train visible masks and scalar measurements."""
from identity_model import *
from measurements import measure
assert not (D/'observations/observation-lock.json').exists()
for p,h in json.loads((D/'source/source-lock.json').read_text()).items():assert sha(p)==h
m=Identity()
targets={'case01':(0,-1),'case02':(1,1),'case03':(2,1),'case04':(4,-1)};tt={};rows={}
for case,(i,v)in targets.items():
 w=np.zeros(5);w[i]=v;P=m.points(w);key=PAIRS[i][0 if v>0 else 1];assert np.max(abs(P-(m.P+m.G['shapes'][key])))==0
 np.save(D/f'truth-private/{case}-actual-nativeP.npy',P);tt[case]={'actualNativeAuthorIdentityKey':key,'actualNativeAuthorKeyStrength':1.0,'signedFamilyVector':w.tolist(),'sourceTrueNativePSHA':sha(D/f'truth-private/{case}-actual-nativeP.npy')}
 rs={}
 for y in TRAIN:
  r=m.render(P,y);alpha=int((r['alpha'][r['masks']['outer']]<128).sum());p=D/f'observations/{case}-{y}-rgb.png';Image.fromarray(r['rgb']).save(p);rr={'rgbSHA':sha(p),'actualVisibleWinningAlphaUnder128':alpha}
  for n,a in r['masks'].items():
   p=D/f'observations/{case}-{y}-{n}.png';Image.fromarray(a.astype(np.uint8)*255).save(p);rr[n]={'sha256':sha(p),'visiblePixels':int(a.sum())}
  rs[y]=(rr,r['masks'])
 meas=measure(rs[0][1],rs[90][1]);rows[case]={'views':{str(y):rs[y][0]for y in TRAIN},'actualTrainSourceMeasurementsPx':meas,'qualifiedAlpha':all(rs[y][0]['actualVisibleWinningAlphaUnder128']==0 for y in TRAIN)}
 print(case,'train alpha',rows[case]['qualifiedAlpha'],'source actual scalar counts',sum(v is not None for k,v in meas.items()if k.startswith('outline')),sum(v is not None for k,v in meas.items()if k.startswith('semantic')),flush=True)
(D/'truth-private/author-native-targets.json').write_text(json.dumps(tt,indent=2))
lock={'sourceNativeFBXSHA':m.rawSHA,'sourceAtlasSHA':m.textureSHA,'actualProtocolSHA':sha(D/'protocol.md'),'fixedTrainCamera':{str(y):m.camera(y).describe()for y in TRAIN},'fixedHeldYaw':HELD,'actualSourceCases':rows,'privateOriginalAuthorTargetsLockSHA':sha(D/'truth-private/author-native-targets.json'),'nativeSignedFamilyOrder':NAMES,'sourceScope':'Actual source 4 native artist identity endpoints, anterior only; target actual held only after freeze.'}
(D/'observations/observation-lock.json').write_text(json.dumps(lock,indent=2));print('actual source train lock',sha(D/'observations/observation-lock.json'))
