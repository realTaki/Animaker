"""Same observed sparse four-station support and compact spatial profile, two native donor mappings."""
from model import *
from scipy.interpolate import PchipInterpolator,CubicHermiteSpline
import subprocess,time
def read_masks(folder,paths,expected):
 m=[]
 for f,h in zip(paths,expected):
  p=folder/f;assert hf(p)==h;x=np.asarray(Image.open(p));assert x.shape==(N,N)and np.all(np.isin(x,[0,255]));m.append(x>0)
 return m
def profiles(q,o):
 n=q['actualKnownNeutralRasterSupport'];ys=np.asarray(o['physicalStationY']);assert np.array_equal(ys,n['physicalStationY'])
 x=np.r_[BOUND[0],ys,BOUND[1]]
 center=np.asarray(o['centerXZ'])-np.asarray(n['centerXZ']);scale=np.asarray(o['halfWidthXZ'])/np.asarray(n['halfWidthXZ'])
 z=np.vstack((np.zeros(4),np.c_[center,np.log(scale)],np.zeros(4)));p=PchipInterpolator(x,z,axis=0);s=p.derivative()(x);s[[0,-1]]=0
 f=CubicHermiteSpline(x,z,s,axis=0)
 assert np.max(abs(f(x)-z))<=1e-12 and np.max(abs(f.derivative()([x[0],x[-1]])))<=1e-12
 nn=q['actualKnownNeutralSections'];c=PchipInterpolator([v['y']for v in nn],[v['sectionCenterXZ']for v in nn],axis=0)
 return f,c,x,z,s
def fit_known(g,q,o):
 p=g['P'];sel=(p[:,1]>BOUND[0])&(p[:,1]<BOUND[1]);assert int(sel.sum())==q['actualFixedLocalV']==76
 f,c,ys,z,s=profiles(q,o);p0=p[sel];center=c(p0[:,1]);pr=f(p0[:,1]);shift=pr[:,:2];scale=np.exp(pr[:,2:]);d=p0[:,[0,2]]-center
 assert np.isfinite(scale).all()and np.all(scale>0)
 A=p.copy();B=p.copy();A[sel,0]=(center+shift+d*scale)[:,0];A[sel,2]=(center+shift+d*scale)[:,1]
 norm=np.linalg.norm(d,axis=1);unit=np.divide(d,norm[:,None],out=np.zeros_like(d),where=norm[:,None]>0);s0=np.linalg.norm(unit/scale,axis=1);rs=np.divide(1.,s0,out=np.ones_like(s0),where=s0>0)
 n=center+shift+d*rs[:,None];B[sel,0]=n[:,0];B[sel,2]=n[:,1]
 assert all(np.array_equal(z0[~sel],p[~sel])and np.array_equal(z0[:,1],p[:,1])for z0 in (A,B))
 receipt={'actualPhysicalProfileYKnots':ys.tolist(),'independentObservedCenterShiftAndLogScaleControls':z.tolist(),'actualMatchedHermiteSlopes':s.tolist(),'same16IndependentObservedControls':True,'actualAnalyticEndpointValueAndDerivativeZero':True,'actualFixedSourceYAndOutsideRegionExact':True,'actualMinScaleMaxScale':[float(scale.min()),float(scale.max())]}
 return A,B,receipt
def main():
 subprocess.run(['sha256sum','-c','protocol.sha256'],cwd=D,check=True);q=json.loads((D/'neutral-qualification.json').read_text());src=json.loads((D/'observations/acquisition.json').read_text());eligible=src['actualQualifiedTargetCases'];assert len(eligible)>0
 g=load(raw(),target=False);assert attrs(g)==q['actualSourceNeutralAttrs']and not g['truth'];n=observe(read_masks(D/'neutral-observations',[f'neutral-{y}.png'for y in TRAIN],q['actualNeutralObservationPNG']));assert n==q['actualKnownNeutralRasterSupport']
 out=D/'frozen';out.mkdir(exist_ok=False);rows={};start=time.monotonic()
 for k in eligible:
  z=src['actualSourceCases'][k];m=observe(read_masks(D/'observations',[f'{k}-{y}.png'for y in TRAIN],z['actualOriginalSourceMaskPNGSHA']));assert m==z['actualObservedSupport']and qualification(n,m)==z['actualObservationQualification']and z['actualObservationQualification']['eligible']
  A,B,receipt=fit_known(g,q,m);arms={}
  for n0,P in [('A',A),('B',B)]:
   p=out/f'{k}-{n0}-positions.npy';np.save(p,P,allow_pickle=False);assert np.array_equal(np.load(p),P)
   arms[n0]={'actualFileSHA':hf(p),'actualNativePositionSHA':ah(P),'actualMovedNativeV':int((np.linalg.norm(P-g['P'],axis=1)>.00005).sum())}
  rows[k]={'actualObservedTargetSupportSHA':sha(json.dumps(m,separators=(',',':')).encode()),'controls':receipt,'arms':arms};print(k,arms,flush=True)
 r={'protocolSHA':hf(D/'protocol.md'),'actualNeutralQualificationSHA':hf(D/'neutral-qualification.json'),'actualObservationAcquisitionSHA':hf(D/'observations/acquisition.json'),'actualOriginalSourceAttrs':attrs(g),'targetNativeShapeValuesNeverRequestedByFit':True,'actualQualifiedTargets':eligible,'cases':rows,'elapsedS':time.monotonic()-start};wr(out/'freeze.json',r);print('actual freeze',hf(out/'freeze.json'))
if __name__=='__main__':main()
