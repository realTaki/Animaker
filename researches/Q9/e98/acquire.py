"""Isolated actual author observation acquisition: render two fixed source views; no candidate, no target P/dP saved."""
from model import *
import subprocess,resource,time
D=Path(__file__).resolve().parent
subprocess.run(['sha256sum','-c','acquisition.sha256'],cwd=D,check=True)
s=time.monotonic();n=json.loads((D/'neutral-qualification.json').read_text())
g=load(raw(),True);assert attrs(g)==n['actualOriginalNativeAttrs']
td=g['truth']['Shoulder_Slim'];P=g['P'];T=P+td;_,_,ob=domains(g)
out=D/'observations';private=D/'truth-private';out.mkdir(exist_ok=False);private.mkdir(exist_ok=False)
m=[]
for k in TRAIN:
 M,h,d=obs_mask(g,T,k);m.append(M)
 Image.fromarray(M.astype('u1')*255).save(out/f'actual-train-mask-{k[1]}.png')
 Image.fromarray(clay(T,g['T'][ob],h,cam(k))).save(out/f'actual-train-clay-{k[1]}.png')
try:
 obs=observe(*m);assert obs['actualRows'] and [(v['actualPixelColumn'],v['actualX_M'])for v in obs['actualRows']]==[(v['actualPixelColumn'],v['actualX_M'])for v in n['actualNeutralMeasured']['actualRows']]
 v=(np.asarray(obs['actualObservedValuesM'])-np.asarray(n['actualNeutralMeasured']['actualObservedValuesM']))*1000
 rms=float(np.sqrt(np.mean(v*v)));cnt=int((abs(v)>=.6).sum());qualified=rms>=.6 and cnt>=3
 reason=None if qualified else 'Locked observed change floor not met'
except AssertionError as e:obs=None;v=None;rms=None;cnt=0;qualified=False;reason=str(e)
receipt={'actualSourceFBXSHA':sha(raw()),'sourceAuthorChannel':'Shoulder_Slim','actualSourceEndpointMetadata':g['meta']['Shoulder_Slim'],'actualSourceQualifies':qualified,'sourceAbstentionReason':reason,'actualTargetObservation':obs,'actualObservedDifferenceMM':None if v is None else v.tolist(),'actualObservedDifferenceRMSMM':rms,'actualScalarsAtLeast0_6MM':cnt,'actualObservationFiles':{p.name:hf(p)for p in out.iterdir()},'sourceAcquisitionProtocolSHA':hf(D/'acquisition-protocol.md'),'neutralQualificationSHA':hf(D/'neutral-qualification.json'),'elapsedS':time.monotonic()-s,'processMaxRSSKiB':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'scope':'Actual source-author endpoint observation only; source-assisted isolated neutral-domain triangles; no target native P/dP to fitting process.'}
wr(out/'acquisition.json',receipt)
wr(private/'actual-author-field-hash.json',{'actualAuthorFieldSHA':ah(td),'sourceAcquisitionSHA':hf(out/'acquisition.json'),'sourceFBXSHA':sha(raw()),'scope':'Hash only; target true values not persisted. Evaluator redecodes original only after both candidates freeze.'})
print(receipt,flush=True)
