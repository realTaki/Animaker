"""Actual original Foot_Slim isolated observation acquisition only; no A/B."""
from model import *
import subprocess,time
subprocess.run(['sha256sum','-c','acquisition.sha256'],cwd=D,check=True);q=json.loads((D/'neutral-qualification.json').read_text());a=raw();g=load(a,target=True);assert attrs(g)==q['actualOriginalNativeAttrs'];td=g['truth']['Foot_Slim'];start=time.monotonic()
out=D/'observations';out.mkdir(exist_ok=False);pri=D/'truth-private';pri.mkdir(exist_ok=False);masks={}
for k,name in zip(TRAIN,('top','profile')):
 m=isolated_mask(g,g['P']+td,k);p=out/f'Foot_Slim-{name}.png';Image.fromarray(m.astype(np.uint8)*255).save(p);masks[name]=m
try:
 o=observes(masks['top'],masks['profile']);native=qual(q['actualKnownNeutralSourceTopProfile'],o);reason=None if native['eligible']else 'Original actual observed source profile outside prospective locked qualification'
except AssertionError as e:o=None;native={'eligible':False};reason=str(e)
r={'actualOriginalSourceRasterSHA':{name:hf(out/f'Foot_Slim-{name}.png')for name in masks},'actualOriginalNeutralQualificationSHA':hf(D/'neutral-qualification.json'),'actualAcquisitionProtocolSHA':hf(D/'acquisition-protocol.md'),'actualSourceObservedSupport':o,'actualSourceObservationQualification':native,'reason':reason,'actualSourceOnlyMasksToFit':True,'elapsedS':time.monotonic()-start}
wr(out/'acquisition.json',r);wr(pri/'actual-author-field-hash.json',{'sourceAcquisitionSHA':hf(out/'acquisition.json'),'actualOriginalTargetDPSHA':ah(td)});print('actual acquisition',hf(out/'acquisition.json'),native,reason,flush=True)
