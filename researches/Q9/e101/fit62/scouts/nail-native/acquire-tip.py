"""Original actual source endpoint acquisition only fixed isolated two views; no model candidate or held render."""
from tip_model import *
import subprocess
subprocess.run(['sha256sum','-c','acquisition.sha256'],cwd=S,check=True)
st=time.monotonic();q=json.loads((S/'tip-neutral-qualification.json').read_text());n,roster=from_neutral(q);h=json.loads((S/'held-neutral-qualification.json').read_text());assert q['qualified']and h['qualified'] and n.shape==(18,)
g=load(raw(),True);assert set(g['truth'])==set(KEYS);P,F=g['P'],g['T'];_,_,O=domains(g)
out=S/'observations';secret=S/'truth-private';out.mkdir(exist_ok=False);secret.mkdir(exist_ok=False)
r={};tt={}
for k in KEYS:
 td=g['truth'][k];p=P+td;allv=[];rr={};reason=None
 for name,angle in TRAIN:
  m,v,d=draw_obs(g,p,angle);Image.fromarray(m.astype('u1')*255).save(out/f'{k}-{name}-mask.png');Image.fromarray(clay(p,F[O],v,cam(angle))).save(out/f'{k}-{name}-clay.png')
  try:
   val,rec=measure(m,name);assert [(a['kind'],a['pixel'],a['fixedPhysicalM'])for a in rec]==[(a['kind'],a['pixel'],a['fixedPhysicalM'])for a in roster[name]];allv.extend(val);rr[name]=rec
  except (ValueError,AssertionError) as e:reason=str(e)
 if reason is None:
  delta=(np.asarray(allv)-n)*1000;RMS=float(np.sqrt(np.mean(delta*delta)));cnt=int((abs(delta)>=.20).sum());qual=RMS>=.20 and cnt>=4;reason=None if qual else 'Observable source change below threshold'
 else:delta=None;RMS=None;cnt=0;qual=False
 r[k]={'sourceAuthorMetadata':g['meta'][k],'actualObservationQualifies':qual,'reason':reason,'actualObservedValuesM':allv if delta is not None else None,'actualRMSDeltaMM':RMS,'actualScalarsAtLeast0_2MM':cnt,'actualDifferenceMM':None if delta is None else delta.tolist(),'records':rr}
 tt[k]=ah(td);print(k,r[k]['actualObservationQualifies'],r[k]['reason'],RMS,cnt,flush=True)
wr(out/'acquisition.json',{'sourceFBXSHA':sha(raw()),'acquisitionProtocolSHA':hf(S/'acquisition-protocol.md'),'neutralQualificationSHA':hf(S/'tip-neutral-qualification.json'),'actualNeutralObservedValuesM':n.tolist(),'actualOriginalNativeAttrs':attrs(g),'actualTargets':r,'actualEligibleKeys':[k for k in KEYS if r[k]['actualObservationQualifies']],'actualFileSHA':{p.name:hf(p) for p in out.iterdir()},'scope':'Only source-assisted actual two training views, no target native arrays persisted or fitter access','elapsedS':time.monotonic()-st,'processMaxRSSKiB':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})
wr(secret/'author-hashes.json',{'actualSourceAcquisitionSHA':hf(out/'acquisition.json'),'privateOriginalAuthorFieldHashes':tt,'nativeTargetArraysNotPersisted':True})
