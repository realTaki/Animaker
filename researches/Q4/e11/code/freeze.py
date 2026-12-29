"""Two original native input controls at full dose each, freeze before actual VRC bilateral target extraction."""
from known import *
import subprocess
if __name__=='__main__':
 subprocess.run(['sha256sum','-c','protocol.sha256'],cwd=D,check=True)
 raw,tx=raw_source();g=load_known(raw);q=json.loads((D/'source-qualification.json').read_text());assert sha(raw)==q['actualOriginalSourceFBXSHA']and sha(tx)==q['actualSourceTextureSHA']
 assert g['meta']==q['actualSourceMetadataAll']and all(v['actualSourceFullWeightsAll100']for v in g['meta'].values())
 out=D/'frozen';out.mkdir(exist_ok=False);cases={}
 for state,r in MAP.items():
  rec={'heldBilateralSourceMetadataOnly':g['meta'][r['target']],'knownSourceControlNames':{a:r[a]for a in ('A','B')},'knownNativeInputActiveRows':int(freeze_input_active(g,state).sum()),'fixedLocalROIByActualHeldYaw':{str(y):roi(g,state,y)for y in HELD}}
  for a in ('A','B'):
   x,z=(g['known'][k]for k in r[a]);ds=[ah(v)for v in (x,z)];assert ds==q['knownActualSourceInputConventions'][state]['knownSourceInputGeometry'][a]['actualKnownInputDeltaSHA']
   # Standard additive morph contract, full +1 each. No target-based correction or weight fit.
   pred=g['P']+x+z;fn=out/f'{state}-{a}-P.npy';np.save(fn,pred);rec[a]={'actualTwoNativeInputWeights':[1.,1.],'nativeKnownInputDeltaSHA':ds,'candidateNativePSHA':hfile(fn),'PArraySHA':ah(pred)}
  if state=='blink':assert rec['A']['PArraySHA']==rec['B']['PArraySHA']
  cases[state]=rec
 res={'actualOriginalSourceFBXSHA':sha(raw),'actualOriginalSourceArchiveSHA':hfile(Z),'actualSourceTextureSHA':sha(tx),'actualNeutralSourceAttributes':digest(g),'sourceOriginalNeutralCameraCenter':g['center'].tolist(),'sourceOriginalNeutralCameraSpan':g['span'],'actualSourceFixedOpticComponents':g['opticComponents'],'sourceActualFixedOpticVCount':len(g['optV']),'sourceActualFixedOpticTCount':len(g['optT']),'casePredictions':cases,'actualSourceQualificationSHA':hfile(D/'source-qualification.json'),'protocolSHA':hfile(D/'protocol.md'),'targetBilateralShapeDisplacementAndHeldNotRead':True}
 wr(out/'freeze.json',res);print('freezeSHA',hfile(out/'freeze.json'));print({k:{'active known':v['knownNativeInputActiveRows'],'ROI':v['fixedLocalROIByActualHeldYaw'],'identical':v['A']['PArraySHA']==v['B']['PArraySHA']}for k,v in cases.items()})
