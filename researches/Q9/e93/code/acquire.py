"""Actual source Hand_M isolated acquisition of original top observation only."""
from model import *
import subprocess,time
subprocess.run(['sha256sum','-c','acquisition.sha256'],cwd=D,check=True);q=json.loads((D/'neutral-qualification.json').read_text());a=raw();g=load(a,target=True);assert attrs(g)==q['actualOriginalNativeAttrs'];td=g['truth']['Hand_M']
out=D/'observations';out.mkdir(exist_ok=False);pri=D/'truth-private';pri.mkdir(exist_ok=False);start=time.monotonic();p=out/'Hand_M-top.png';m=mask(g,g['P']+td,topcam());Image.fromarray(m.astype(np.uint8)*255).save(p)
try:
 o=top_observe(m,q['actualKnownDigitSourceMetadata']);native=observed_qualification(q['actualKnownNeutralTopObservation'],o);reason=None if native['eligible']else 'Actual original target observed motion scope outside locked qualification'
except AssertionError as e:o=None;native={'eligible':False};reason=str(e)
r={'actualOriginalSourceTopPNGSHA':hf(p),'actualOriginalNeutralQualificationSHA':hf(D/'neutral-qualification.json'),'acquisitionProtocolSHA':hf(D/'acquisition-protocol.md'),'actualObservedSupport':o,'actualTargetObservationQualification':native,'reason':reason,'sourceActualMasksOnlyToFitter':True,'elapsedS':time.monotonic()-start}
wr(out/'acquisition.json',r);wr(pri/'actual-original-target-field-hash.json',{'sourceAcquisitionSHA':hf(out/'acquisition.json'),'actualOriginalTargetDPSHA':ah(td)});print('actual acquisition',hf(out/'acquisition.json'),native,reason,flush=True)
