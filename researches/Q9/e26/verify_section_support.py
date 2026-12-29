"""Read-only post-freeze parity on actual source RGB and candidate renders. No fit."""
from body_model import D,sha,rgb_mask,SIZE
from section_measurements import *
from section_support import *
from PIL import Image
import json
rows=[];checks=0
def run(fn0,fn1,expected=None):
    global checks
    m=[bright_background_mask(np.asarray(Image.open(p)))for p in [fn0,fn1]]
    for p,z in zip([fn0,fn1],m):assert np.array_equal(z,rgb_mask(np.asarray(Image.open(p))))
    v=measured(*m,'A')
    if expected is not None:assert v==expected
    for mode,st in stations('A').items():
        for s in st:
            q=observed_section_endpoints(m[1] if mode=='profile' else m[0],s,axis='column'if mode=='arm'else'row',support=(SIZE[1]//2,SIZE[1])if mode=='front'else None)
            assert q==v[mode][str(s)];checks+=1
    rows.append({'actualRGBSHA':[sha(fn0),sha(fn1)],'all237ActualEndpointPairsExact':True})
obs=json.loads((D/'observations/observation-lock.json').read_text())
run(D/'results/neutral-0.png',D/'results/neutral-90.png')
for c,x in obs['actualSourceCases'].items():
    run(D/f'observations/{c}-0.png',D/f'observations/{c}-90.png',x['actualMeasuredEndpointsPx'])
fr=json.loads((D/'results/candidate-freeze.json').read_text())
for c in fr['actualCases']:
    for a in c['arms']:
        n=a['arm'];run(D/f'results/held/{c["case"]}-{n}-0.png',D/f'results/held/{c["case"]}-{n}-90.png',a['actualFinalMeasurementsPx'])
def reject(fn,*args,**kw):
    try:fn(*args,**kw)
    except ValueError:return
    raise AssertionError('accepted invalid contract')
# Invalid API arguments only; no fabricated modeling examples.
m=bright_background_mask(np.asarray(Image.open(D/'results/neutral-0.png')))
for k,v in [('axis','bad'),('support',(300,200)),('half_band',True),('min_valid',4),('half_band',-1)]:
    reject(observed_section_endpoints,m,47,**{k:v})
reject(observed_section_endpoints,m,0)
reject(observed_section_endpoints,m.astype(np.uint8),47)
reject(bright_background_mask,np.asarray(Image.open(D/'results/neutral-0.png')),True)
out={'actualModuleSHA':sha(D/'section_support.py'),'candidateFreezeSHA':sha(D/'results/candidate-freeze.json'),'actualRGBPairs':len(rows),'actualEndpointPairChecks':checks,'rows':rows,'badArgumentGuards':8,'scope':'Pure postfreeze extraction, actual frozen source/candidate RGB only; no new render, fit or geometry. Model-specific station calibration remains explicit.'}
(D/'results/section-support-replay.json').write_text(json.dumps(out,indent=2));print(json.dumps({k:v for k,v in out.items()if k!='rows'},indent=2))
