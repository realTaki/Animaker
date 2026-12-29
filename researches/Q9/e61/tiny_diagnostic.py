"""Post-lock descriptive source-safe readback of already frozen supported tiny slots; no gate/fit changes."""
from source import *
from quantize import check_lock
if __name__=='__main__':
 check_lock('candidate-freeze.sha256');rr={}
 for role in cfg()['roleOrder']:
  m,z=source(role);W=z['W'].astype(float);W/=W.sum(1,keepdims=True);rr[role]={}
  for arm,M,ct in [('U8',255,5121),('U16',65535,5123)]:
   d,b=unpack(D/'candidates'/f'{role}-{arm}.glb');Q,_,_=inspect_layout(d,b,ct);s=(W>0)&(W<1/M);err=(Q.astype(float)/M-W)[s]
   rr[role][arm]={'actualPositiveSlotsBelowOneQuantum':int(s.sum()),'actualAllOriginalTinyPositiveSlotsRetained':int((Q[s]>0).sum()),'actualTinyOriginalNormalizedWeightMin':float(W[s].min())if s.any()else None,'actualQuantizedTinySlotsAtOneUnit':int((Q[s]==1).sum()),'actualTinyAbsoluteInflationMedianMax':([float(np.median(err)),float(err.max())]if s.any()else None),'actualOriginalTinyAbsErrorSum':float(abs(err).sum()),'actualAllPositiveSupportExact':np.array_equal(Q>0,W>0)}
 dump(D/'tiny-diagnostic.json',{'scope':'Post-freeze descriptive exact source normalized tiny-slot support readback; no candidate/gate changes. Original source known positive weights below quantum are inflated to preserve support rather than discarded.','actualCandidateFreezeSHA256':S(D/'candidate-freeze.sha256'),'roles':rr});print(json.dumps(rr,indent=2))
