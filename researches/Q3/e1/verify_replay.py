"""Compare clean actual replay to historical source-free results; optional exact private artifact comparison."""
from pathlib import Path
import argparse,json,hashlib
import numpy as np
HERE=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def clean(x):
 if isinstance(x,dict):return {k:clean(v)for k,v in x.items()if k not in ['runtimeSeconds','fitSeconds','acquisitionWallSeconds','frozen','captureSeconds','totalAcquisitionWallSeconds','timestampNs','observedOnly','fitWall','fitCPU','freezeSHA256']}
 if isinstance(x,list):return [clean(v)for v in x]
 return x
EARLY={'visual-hull','smooth-distal','known-light','rich-section'}
def verify_early(name,b,stored):
 # Match actual historical evaluator schema to stored measured scalar results.
 methods=stored['methods']; expected={m['method'] for m in methods}
 if name=='smooth-distal':
  if len(methods)!=1:raise ValueError('Smooth distal aggregate must contain one method.')
  rows={methods[0]['method']: b}
 else:
  rows=b.get('results')
  if not isinstance(rows,dict) or set(rows)!=expected:raise ValueError(f'{name}: historical method set mismatch.')
 for m in methods:
  x=rows[m['method']]
  if name=='visual-hull':
   actual={'meanIoU':x['meanHeldIoU'],'meanDepthMAE_mm':x['meanDepthMAE']*1000,'surfaceRMS_mm':x['surfaceRMS']*1000,'gapSourcePixels':x['sumSourceGapPixels'],'gapFalseFill':x['sumFalseGapFill'],'topology':x['topology']}
  elif name=='smooth-distal':
   actual={'meanIoU':x['meanHeldIoU'],'meanDepthMAE_mm':x['meanDepthMAE']*1000,'surfaceRMS_mm':x['surfaceRMS']*1000,'gapSourcePixels':x['gapSourcePixels'],'gapFalseFill':x['gapFalseFill'],'topology':x['candidateTopology'],'frames':x['frames']}
  else:
   actual={k:x[k] for k in ('meanIoU','observedNormalMAE','cueCoverage','topology','topoPass','continuityPass')}
   actual.update(meanDepthMAE_mm=x['meanDepthMAE']*1000,surfaceRMS_mm=x['surfaceRMS']*1000)
   if name=='rich-section':actual.update(roughness=x['roughness'],roughnessPass=x['roughnessPass'])
  want={k:v for k,v in m.items()if k!='method'}
  if actual!=want:raise ValueError(f'{name}: measured result mismatch for {m["method"]}.')
 if name=='rich-section' and b.get('secondaryInteraction')!=stored.get('secondaryInteraction'):
  raise ValueError('Rich-section secondary interaction differs.')
def verify(work,orig_keqing=None,orig_ayaka=None):
 W=Path(work)/'code';R=json.loads((HERE/'receipts/aggregate-results.json').read_text());allout={}
 studies=[('cluster','keqing','q3-cluster-real-v1'),('correspondence','keqing','q3-correspondence-real-v1'),('oracle-ids','keqing','q3-oracle-ids-real-v1'),('visible-ridges','keqing','q3-visible-ridges-real-v1'),('adaptive','ayaka','q3-adaptive-camera-real-v1'),('visible-selection','ayaka','q3-visible-marker-selection-real-v1'),('targeted-side','ayaka','q3-targeted-side-views-real-v1'),('two-pendant','ayaka','q3-two-side-locks-real-feasibility-v1'),('visual-hull','keqing','q3-real-v1'),('smooth-distal','keqing','q3-smooth-real-v1'),('known-light','keqing','q3-camber-real-v1'),('rich-section','keqing','q3-rich-real-v1')]
 receipt_path=Path(work)/'replay-receipt.json'
 if not receipt_path.is_file():
  raise ValueError('Completed replay-receipt.json required; run the actual experiment first.')
 declared=json.loads(receipt_path.read_text())
 if not isinstance(declared,dict) or not declared or set(declared)-{name for name,_,_ in studies}:
  raise ValueError('Replay receipt must declare a nonempty known study subset.')
 for name,asset,sub in studies:
  rep=W/asset/sub;result_filename='result.json'if name=='cluster'or name in EARLY else 'receipt.json';path=rep/'evaluation'/result_filename
  if name not in declared:
   if path.exists():raise ValueError(f'{name}: undeclared evaluation exists.')
   continue
  if not path.is_file():raise ValueError(f'{name}: declared evaluation is missing.')
  stored=R[name]; recorded=declared[name]
  if not isinstance(recorded,dict) or recorded.get('replayResultSHA256')!=sha(path) or recorded.get('historicalResultSHA256')!=stored['resultSHA256']:
   raise ValueError(f'{name}: replay or historical result hash mismatch.')
  b=json.loads(path.read_text())
  gate=b.get('primaryGate'if name=='rich-section'else 'gate')
  if recorded.get('gate')!=gate or gate!=stored['gate']:
   raise ValueError(f'{name}: gate mismatch.')
  if name=='targeted-side' and b.get('passed') is not stored['strictPass']:
   raise ValueError(f'{name}: strict aggregate outcome mismatch.')
  if name=='two-pendant':
   if b.get('numericPass') is not stored['strictPass'] or set(b.get('results',{}))!={'A','B'}:
    raise ValueError(f'{name}: strict outcome or method set mismatch.')
   for k in ('sourceScope','sourceTopology','sourceClearance','sourceStats','results'):
    if k not in b or clean(b[k])!=clean(stored[k]):raise ValueError(f'{name}: measured result mismatch in {k}.')
  elif name in EARLY:verify_early(name,b,stored)
  elif name=='cluster':
   if not isinstance(b.get('results'),dict) or set(b['results'])!={m['method'] for m in stored['methods']}:
    raise ValueError(f'{name}: method set mismatch.')
   for m in stored['methods']:
    x=b['results'][m['method']];g=x['geometry']
    assert m['meanIoU']==x['meanIoU'] and m['meanDepthMAE_mm']==x['meanDepthMAE']*1000 and m['surfaceRMS_mm']==x['surfaceRMS']*1000
    assert m['strictPairs']==g['strictTotal'] and m['gapFalseFill']==x['gapFill'] and m['gapSourcePixels']==x['gapPixels']
  else:
   if not isinstance(b.get('methods'),list) or len(b['methods'])!=len(stored['methods']):
    raise ValueError(f'{name}: method count mismatch.')
   for x,m in zip(b['methods'],stored['methods']):
    for k,v in clean(m).items():
     if k=='acceptedPerComponent' and k not in x:
      assert v==[sum(q['accepted'] and q['component']==j for q in x['byMarker'])for j in range(4)]
     else:assert k in x and clean(x[k])==v,(name,k)
  info={'storedAggregateAndAllGateFlagsExact':True,'originalReceiptSHA256':stored['resultSHA256'],'cleanReplayReceiptSHA256':sha(path)}
  root=orig_keqing if asset=='keqing'else orig_ayaka
  if root is not None and name not in EARLY:
   orig=Path(root)/sub;a=json.loads((orig/'evaluation'/result_filename).read_text());assert clean(a)==clean(b),(name,'deterministic result')
   train_png=list((orig/'train').rglob('*.png'));identical=sum(sha(p)==sha(rep/'train'/p.relative_to(orig/'train'))for p in train_png);assert identical==len(train_png),(name,'train png')
   candidate_meshes=candidate_json=0
   if name=='cluster':
    for f in ['assembled-before','final-joint']:
     x=np.load(orig/f'candidate/{f}.npz');y=np.load(rep/f'candidate/{f}.npz');assert x.files==y.files
     assert all(np.array_equal(x[k],y[k])for k in x.files)
     assert clean(json.loads((orig/f'candidate/{f}-controls.json').read_text()))==clean(json.loads((rep/f'candidate/{f}-controls.json').read_text()))
     candidate_meshes+=1;candidate_json+=1
   else:
    for p in sorted((orig/'candidate').glob('*.json')):
     assert clean(json.loads(p.read_text()))==clean(json.loads((rep/'candidate'/p.name).read_text())),(name,p.name)
     candidate_json+=1
   if name=='two-pendant':
    for arm in ['A','B']:
     x=np.load(orig/f'candidate/{arm}.npz');y=np.load(rep/f'candidate/{arm}.npz');assert x.files==y.files
     assert all(np.array_equal(x[k],y[k])for k in x.files);candidate_meshes+=1
   if name=='adaptive':
    for arm in ['H','M']:
     for i in range(8):
      for t in ['obs','decision']:
       p=f'train/{arm}/{t}-{i:02}.json';assert clean(json.loads((orig/p).read_text()))==clean(json.loads((rep/p).read_text())),p
    info['sixteenActualCameraObservationsAndDecisionScoresExact']=True
   info.update(deterministicFullActualResultExactExceptTimingAndReplayManifest=True,allActualTrainingPNGsByteExact=f'{identical}/{len(train_png)}',candidateMeshArrayBitExactCount=candidate_meshes,candidateRecordSemanticExactCount=candidate_json)
  allout[name]=info
 if set(allout)!=set(declared):raise ValueError('All declared studies must be verified.')
 return allout
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--workdir',required=True,type=Path);p.add_argument('--private-original-keqing',type=Path);p.add_argument('--private-original-ayaka',type=Path);a=p.parse_args()
 print(json.dumps(verify(a.workdir,a.private_original_keqing,a.private_original_ayaka),indent=2))
