"""Candidate processes original source known anchors and actual source-rendered observed masks only. No true M Shape Vertices or truth-private path."""
from model import *
from scipy.interpolate import PchipInterpolator
import subprocess,time
if __name__=='__main__':
 subprocess.run(['sha256sum','-c','protocol.sha256'],cwd=D,check=True);A=raw();g=load(A,target=False);assert not g['truth'];q=json.loads((D/'source-qualification.json').read_text());obsdir=D/'observations';ac=json.loads((obsdir/'acquisition.json').read_text());assert attrs(g)==q['actualOriginalNativeAttrs'] and ac['actualSourceQualificationSHA']==hf(D/'source-qualification.json') and ac['protocolSHA']==hf(D/'protocol.md')
 rows={};eligible=[];actual={}
 for k,f in FAMILIES.items():
  x=ac['cases'][k];masks=[]
  for j,n in enumerate(x['actualSourceMaskFiles']):
   p=obsdir/n;assert hf(p)==x['actualSourceMaskFileSHA'][j];v=np.asarray(Image.open(p));assert set(np.unique(v))<={0,255};m=v>0;assert ah(m)==x['actualSourceMaskRawSHA'][j];masks.append(m)
  ps=[q['knownSourceCalibration'][k][s]['scalarMeanMM']for s in ('Slim','N','L')]
  if not x['targetMaskStationSupportValid']:rows[k]={'knownStateScalarMM':ps,'eligible':False,'reason':'actual source raster station validity failed'};continue
  m=measure(k,masks);assert m==x['measured'];p=m['scalarMeanMM'];ok=bool(ps[1]+.05<p<ps[2]-.05);rows[k]={'knownStateScalarMM':ps,'actualTargetObservedScalarMM':p,'actualTargetSixObservedWidthsMM':m['actualSixWidthsMM'],'eligible':ok,'reason':None if ok else 'observed source M scalar off/near N→L bracket'}
  if ok:eligible.append(k)
 fr={'actualSourceQualificationSHA':hf(D/'source-qualification.json'),'protocolSHA':hf(D/'protocol.md'),'actualSourceMaskAcquisitionSHA':hf(obsdir/'acquisition.json'),'actualTargetMFieldNeverRequestedByFit':True,'actualSourceOriginalNativeAttrs':attrs(g),'actualMeasurementQualification':rows,'actualEligibleFamilies':eligible,'cases':{}}
 if len(eligible)<2:wr(D/'qualification-stop.json',fr);print('source observation qualification STOP',len(eligible),eligible);sys.exit(0)
 fd=D/'frozen';fd.mkdir(exist_ok=False);P=g['P'];t0=time.monotonic()
 for k in eligible:
  x=rows[k];ps=np.asarray(x['knownStateScalarMM']);p=x['actualTargetObservedScalarMM'];s=g['known'][k+'_Slim'];b=g['known'][k+'_L']
  assert ah(s)==q['knownSourceCalibration'][k]['Slim']['originalKnownFieldSHA']and ah(b)==q['knownSourceCalibration'][k]['L']['originalKnownFieldSHA']
  known=np.stack([s,np.zeros_like(P),b]);curve=PchipInterpolator(ps,known,axis=0,extrapolate=False);assert np.max(abs(curve(ps)-known))<1e-12
  def linear(v):
   j=int(np.clip(np.searchsorted(ps,v,side='right')-1,0,len(ps)-2));u=(v-ps[j])/(ps[j+1]-ps[j]);return (1-u)*known[j]+u*known[j+1]
  assert np.max(abs(np.stack([linear(x)for x in ps])-known))<1e-12
  support=np.any(known!=0,axis=(0,2));rr={'sameSourceKnownAnchorExact':True,'sameSourceKnownSupportSHA':ah(support),'knownSourceSupportV':int(support.sum()),'arms':{}}
  for a,d in [('A',linear(p)),('B',curve(p))]:
   assert np.isfinite(d).all() and not d[~support].any()
   fn=fd/f'{k}-{a}-delta.npy';np.save(fn,d);assert np.array_equal(np.load(fn),d);rr['arms'][a]={'actualNativeDPFileSHA':hf(fn),'actualNativeDPArraySHA':ah(d)}
  fr['cases'][k]=rr
 fr['actualCandidateInterpolationAndSidecarSec']=time.monotonic()-t0;wr(fd/'freeze.json',fr);print('actual freeze',hf(fd/'freeze.json'),'eligible',eligible,'time',fr['actualCandidateInterpolationAndSidecarSec'])
