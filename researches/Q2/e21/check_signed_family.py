"""Read-only, no new fitting/render. Actual frozen Q2/e21 P and bank residual parity."""
from signed_family import *
from identity_model import Identity,D,sha
import json
m=Identity();freeze=json.loads((D/'results/candidate-freeze.json').read_text());ob=json.loads((D/'observations/observation-lock.json').read_text())
assert m.P.dtype==m.delta.dtype==np.float64
rows=[];probes=0
for c in freeze['cases']:
  target=ob['actualSourceCases'][c['case']]['actualTrainSourceMeasurementsPx']
  for a in c['arms']:
    exact=np.load(D/f"results/candidates-private/{c['case']}-{a['arm']}-P.npy")
    p=evaluate_signed_families(m.P,m.delta,a['w'])
    assert np.array_equal(p,exact)
    keys=a['actualObservedDimensions'];n=a['actualOutlineRows'];groups=[keys[:n]]+([keys[n:]] if a['actualSemanticRows'] else [])
    for bank in freeze['common21PhysicalBankActualMeasures']:
      found=next(q for q in a['allCommonProbeScores'] if q['family']==bank['family'] and q['value']==bank['value'])
      r=grouped_measurement_residual(bank['measurementsPx'],target,groups,invalid=any(bank['alpha'].values()))
      assert float(r@r)==found['dataScore'];probes+=1
    r=grouped_measurement_residual(a['actualFinalTrainMeasuresPx'],target,groups,invalid=any(a['actualFinalTrainAlpha'].values()))
    assert float(r@r)==a['finalDataObjective']
    rows.append({'case':c['case'],'arm':a['arm'],'actualFrozenCandidateSHA':a['candidateSHA'],'PExact':True,'bank21AndFinalScoreExact':True})
def reject(fn,*args,**kw):
 try:fn(*args,**kw)
 except ValueError:return
 raise AssertionError('accepted invalid input')
for w in [[False]*5,[float('nan')]*5,[1.1]*5,[0]*4,[0j]*5]:
 reject(evaluate_signed_families,m.P,m.delta,w)
for p in [m.P.astype(complex),m.P.astype(bool),m.P[:0],m.P[:,:2]]:
 reject(evaluate_signed_families,p,m.delta,np.zeros(5))
for kw in [{'missing_penalty':False},{'missing_penalty':0},{'invalid':'yes'}]:
 reject(grouped_measurement_residual,{'a':None},{'a':0},[['a']],**kw)
reject(grouped_measurement_residual,{'a':1},{'a':None},[['a']])
reject(grouped_measurement_residual,{}, {'a':1}, [['a']])
reject(grouped_measurement_residual,{'a':1},{'a':1},[['a'],['a']])
# Actual one native-qualified source row, deliberately absent measurement guard only.
q=freeze['common21PhysicalBankActualMeasures'][0]['measurementsPx'];key='semantic.front.eyeCenterY'
assert grouped_measurement_residual({key:None},q,[[key]])[0]==20.
out={'moduleSHA':sha(D/'signed_family.py'),'actualFrozenCandidateSHA':sha(D/'results/candidate-freeze.json'),'actualExactEightNativeP':rows,'actualAllBankScoresExact':probes,'actualFinalScoresExact':len(rows),'invalidContractGuards':15,'noNewRenderOrFit':True,'scope':'Post-freeze pure extraction. Actual measurement roster fixed to known-source gauge in measurements.py; no source detector, camera or general inverse safety claim.'}
(D/'results/signed-family-replay.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
