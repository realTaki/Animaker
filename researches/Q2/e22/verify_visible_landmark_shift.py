"""Postfreeze actual observations and recorded candidate forward scores, no new renders/fit."""
from gaze_model import D,sha,cue,roi_for
from visible_landmark_shift import *
from PIL import Image
import json,numpy as np
N=json.loads((D/'results/neutral-observation-lock.json').read_text())['actualNeutralRows']
O=json.loads((D/'observations/observation-lock.json').read_text());F=json.loads((D/'results/candidate-freeze.json').read_text());E=json.loads((D/'results/evaluation.json').read_text())
obs={};actualRGB=0
for y,n in N.items():
    roi=roi_for(n['roi'])
    for k in ['visible','isolated']:
        fn=D/f'results/neutral-{int(y):+d}-{k}.png';assert sha(fn)==n[f'{k}RGBSHA']
        assert cue_centroid(cue(np.asarray(Image.open(fn)))&roi)==n[f'{k}Neutral'];actualRGB+=1
for c,q in O['actualCases'].items():
    obs[c]={}
    for y,v in q['views'].items():
        f=D/f'observations/{c}-{int(y):+d}.png';assert sha(f)==v['rgbSHA']
        s=cue_centroid(cue(np.asarray(Image.open(f)))&roi_for(N[y]['roi']));assert s==v['actualObservedCue'];obs[c][y]=s;actualRGB+=1
checks=0;probes=0;missing=0
for c in F['actualCases']:
    for a in c['arms']:
        nb='isolatedNeutral'if a['arm']=='A'else'visibleNeutral'
        for z in a['actualBankProposals']+a['actualFineProposals']:
            xx=[]
            for y,v in z['perView'].items():
                pred=v['actualForwardCue']['centroidXY']
                rr=shift_residual(obs[c['case']][y]['centroidXY'],N[y]['visibleNeutral']['centroidXY'],pred,N[y][nb]['centroidXY'])
                assert rr.tolist()==v['fixedResidualPx'];xx.extend(rr.tolist());checks+=1;missing+=pred is None
            assert float(np.mean(np.square(xx)))==z['meanSquaredPixelResidual'];probes+=1
        z=a['actualFinalPerView'];xx=[]
        for y,v in z.items():
            rr=shift_residual(obs[c['case']][y]['centroidXY'],N[y]['visibleNeutral']['centroidXY'],v['actualForwardCue']['centroidXY'],N[y][nb]['centroidXY'])
            assert rr.tolist()==v['fixedResidualPx'];xx.extend(rr.tolist())
        assert float(np.mean(np.square(xx)))==a['actualFinalObservedShiftScore']
def reject(fn,*a,**k):
    try:fn(*a,**k)
    except ValueError:return
    raise AssertionError('accepted bad contract')
current=cue(np.asarray(Image.open(D/'results/neutral-+58-visible.png')))
reject(cue_centroid,current.astype('u1'));reject(cue_centroid,current,True);reject(cue_centroid,current,0)
for args in [(None,[0,0],[0,0],[0,0]),([0,0],[0,0],[1j,0],[0,0]),([0,0],[0,np.nan],[0,0],[0,0]),([0,0],[0,0],[0],[0,0])]:reject(shift_residual,*args)
reject(shift_residual,[0,0],[0,0],[0,0],[0,0],missing_penalty=False)
heldExact=[]
for c in E['actualCases']:
    for y,z in c.get('heldViews',{}).items():
        h=z['actualRGBSHA']
        assert h['source']==h['B']
        heldExact.append({'case':c['case'],'knownHeldYaw':y,'actualSourceAndBPNGByteExact':h['source'],'actualSourceAndAAlsoExact':h['source']==h['A']})
out={'actualModuleSHA':sha(D/'visible_landmark_shift.py'),'actualCandidateFreezeSHA':sha(D/'results/candidate-freeze.json'),'actualEvaluationSHA':sha(D/'results/evaluation.json'),'actualNeutralAndTargetRGBParity':actualRGB,'actualCandidateProposalRecordedScoreParity':probes,'actualRecordedPerViewResidualParity':checks,'actualRecordedMissingPredictions':missing,'actualFinalScoreParity':4,'actualBSourceHeld10PNGByteExact':heldExact,'invalidArgumentGuards':8,'scope':'Post-freeze replay of real source RGB measurements and actual recorded forward scores. Pure observed mask centroid/neutral-corrected displacement residual; no new render/fit/target visibility inference. Candidate operator must qualify actual visibility.'}
(D/'results/visible-landmark-shift-replay.json').write_text(json.dumps(out,indent=2));print(json.dumps({k:v for k,v in out.items()if k!='actualBSourceHeld10PNGByteExact'},indent=2))
