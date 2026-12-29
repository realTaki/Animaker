"""Post-freeze source observed magnitude and already computed final data-J rank proxies."""
from body_model import D,sha
from section_measurements import stations
import numpy as np,json
q=json.loads((D/'results/candidate-freeze.json').read_text());o=json.loads((D/'observations/observation-lock.json').read_text());p=json.loads((D/'results/neutral-section-roster.json').read_text())['actualNeutralMeasurementsPx']
rows=[]
for c in q['actualCases']:
    x=o['actualSourceCases'][c['case']]['actualMeasuredEndpointsPx'];z={'case':c['case'],'arms':[]}
    for a in c['arms']:
        arm=a['arm'];v=np.array([np.array(x[k][str(s)])-p[k][str(s)]for k,r in stations(arm).items()for s in r]).ravel();sv=np.array(a['dataSingularValues'])
        z['arms'].append({'arm':arm,'actualNonzeroEndpointCount':int(np.count_nonzero(v)),'observationCount':len(v),'actualMaxChangeFromNeutralPx':float(abs(v).max()),'actualRMSChangeFromNeutralPx':float(np.sqrt(np.mean(v*v))),
                          'actualFinalDataSingularValues':sv.tolist(),'actualEffectiveModesNormalizedPoint1PxPerPoint1Coeff':int((sv>=1).sum()),'actualEffectiveModesNormalized1PxPerPoint1Coeff':int((sv>=10).sum())})
    rows.append(z)
out={'candidateFreezeSHA':sha(D/'results/candidate-freeze.json'),'actualSourceObservationLockSHA':sha(D/'observations/observation-lock.json'),'cases':rows,'scope':'Actual unperturbed original author observed endpoint displacements from neutral and already frozen finite raster Jacobian sensitivity at fitted coefficients. Thresholds are normalized residual-mode sensitivity proxies not statistical confidence intervals or measured robustness to noisy input.'}
(D/'results/source-observation-sensitivity.json').write_text(json.dumps(out,indent=2))
print(json.dumps(out,indent=2))
