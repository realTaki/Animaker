"""Isolated actual source observation acquisition; exports actual source masks/measurements only."""
from model import *
import subprocess,time
subprocess.run(['sha256sum','-c','acquisition.sha256'],cwd=D,check=True)
s=json.loads((D/'neutral-qualification.json').read_text());a=raw();g=load(a,target=True);assert attrs(g)==s['actualSourceNeutralAttrs']
out=D/'observations';out.mkdir(exist_ok=False);pri=D/'truth-private';pri.mkdir(exist_ok=False);results={};t0=time.monotonic();tru={}
for k in KEYS:
 td=g['truth'][k];P=g['P']+td;m=[];hs=[]
 for y in TRAIN:
  h,_=render(g,P,y);z=h>=0;p=out/f'{k}-{y}.png';Image.fromarray(z.astype(np.uint8)*255).save(p);m.append(z);hs.append(hf(p))
 try:
  o=observe(m);q=qualification(s['actualKnownNeutralRasterSupport'],o);reason=None if q['eligible']else 'Observed source movement/ratio/center gate failed'
 except AssertionError as e:
  o=None;q={'eligible':False};reason=str(e)
 results[k]={'actualOriginalSourceMaskPNGSHA':hs,'actualObservedSupport':o,'actualObservationQualification':q,'reason':reason};tru[k]={'actualOriginalNativeTargetDPSHA':ah(td)}
 print(k,results[k],flush=True)
r={'actualNeutralQualificationSHA':hf(D/'neutral-qualification.json'),'acquisitionProtocolSHA':hf(D/'acquisition-protocol.md'),'actualSourceCases':results,'actualAllOriginalTargetObservationsFromIsolatedSource':True,'actualQualifiedTargetCases':[k for k,v in results.items()if v['actualObservationQualification']['eligible']],'elapsedS':time.monotonic()-t0}
wr(out/'acquisition.json',r);wr(pri/'actual-original-target-field-hashes.json',{'actualSourceAcquisitionSHA':hf(out/'acquisition.json'),'actualOriginalAuthorKeys':tru});print('actual acquisition',hf(out/'acquisition.json'),r['actualQualifiedTargetCases'],flush=True)
