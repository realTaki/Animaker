"""Acquisition only: actual artist-bound native VRC endpoints, actual two-axis observed image masks.
No fitting. Full target P/author key evaluator-only."""
from oral_model import *
assert not (D/'observations/observation-lock.json').exists()
for p,h in json.loads((D/'source/source-lock.json').read_text()).items():assert sha(p)==h,p
m=Oral();srcq=json.loads((D/'results/native-qualification.json').read_text());assert srcq['nativeFBXSHA']==m.m.rawSHA and srcq['actualPrefab1_0']['prefabSHA']=='1989de66132bb22b118d18b5df9dc89a144e8a277b0484aadb4a29f60b649948'
actual={'case01':'vrc.v.aa','case02':'vrc.v.ih','case03':'vrc.v.ou'};targetrec={};rows={}
for case,key in actual.items():
 assert key in m.k and key in srcq['actualPrefab1_0']['visemeKeys'];w=np.zeros(len(m.k));w[m.k.index(key)]=1;P=m.points(w);assert np.array_equal(P[m.eye],m.P[m.eye])and np.array_equal(P[m.tongue],m.P[m.tongue]);np.save(D/f'truth-private/{case}-author-nativeP.npy',P)
 targetrec[case]={'key':key,'nativeCreatorStoredStrength':1.0,'nativeTargetPSHA':sha(D/f'truth-private/{case}-author-nativeP.npy'),'trueOriginalNativeSourceMappedIndex':srcq['actualPrefab1_0']['visemeKeys'].index(key)}
 rows[case]={}
 for y in TRAIN:
  a=m.render(P,y);p=D/f'observations/{case}-{y}-rgb.png';Image.fromarray(a['rgb']).save(p);r={'rgbSHA':sha(p)}
  for name,mask in a['masks'].items():
   q=D/f'observations/{case}-{y}-{name}.png';Image.fromarray(mask.astype(np.uint8)*255).save(q);r[name]={'sha256':sha(q),'foregroundPixels':int(mask.sum())}
  rows[case][str(y)]=r
 print(case,'two actual observed creator-endpoint renders', {y:{k:v['foregroundPixels']for k,v in q.items()if k!='rgbSHA'}for y,q in rows[case].items()},flush=True)
(D/'truth-private/actual-native-endpoint-targets.json').write_text(json.dumps(targetrec,indent=2))
out={'actualNativeSourceFBXSHA':m.m.rawSHA,'sourceOriginalAtlasSHA':m.m.textureSHA,'sourceCreatorPrefabSHA':srcq['actualPrefab1_0']['prefabSHA'],'actualSourceRoster':m.k,'protocolSHA':sha(D/'protocol.md'),'sourceQualificationSHA':sha(D/'results/native-qualification.json'),'fixedTrainCameras':{str(y):m.camera(y).describe()for y in TRAIN},'fixedHeldYaw':HELD,'sourceObservedCases':rows,'privateTargetLockSHA':sha(D/'truth-private/actual-native-endpoint-targets.json'),'scope':'Original actual native author viseme endpoints, known shape functions. Only train actual visible raster files to fitter; no true native target key/P or held renders.'}
(D/'observations/observation-lock.json').write_text(json.dumps(out,indent=2));print('observation lock',sha(D/'observations/observation-lock.json'),flush=True)
