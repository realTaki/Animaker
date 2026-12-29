"""Actual source-mask-only same-16-observation global versus longitudinal local forefoot profile."""
from model import *
from scipy.interpolate import PchipInterpolator,CubicHermiteSpline
import subprocess,time
def png(p,h):
 assert hf(p)==h;x=np.asarray(Image.open(p));assert x.shape==(N,N)and np.all(np.isin(x,[0,255]));return x>0
def controls(n,t,origin):
 n=np.asarray(n,float).reshape(4,2,2);t=np.asarray(t,float).reshape(4,2,2);o=np.asarray(origin,float)
 # Each axis contributes 4x2 observed coherent support constraints, equal observation rows.
 A=[];cond=[]
 for i in range(2):
  x=n[:,i].ravel()-o[i];y=(t[:,i]-n[:,i]).ravel();X=np.column_stack((x,np.ones_like(x)));c,_,r,_=np.linalg.lstsq(X,y,rcond=None)
  assert r==2; A.append(c);cond.append(float(np.linalg.cond(np.column_stack((x/.05,np.ones_like(x))))))
 A=np.asarray(A);ratio=(t[:,:,1]-t[:,:,0])/(n[:,:,1]-n[:,:,0]);trans=(t[:,:,0]-n[:,:,0])-(ratio-1)*(n[:,:,0]-o)
 B=np.stack((ratio-1,trans),axis=-1)
 assert max(cond)<10 and np.all((1+A[:,0]>=.75)&(1+A[:,0]<=1.25))and abs(A[:,1]).max()<=.012
 assert np.all((ratio>=.75)&(ratio<=1.25))and abs(trans).max()<=.012
 assert np.allclose(o[None,:,None]+(n-o[None,:,None])*(1+B[:,:,0,None])+B[:,:,1,None],t,atol=1e-12)
 return A,B,cond
def fit_known(g,q,obs):
 P=g['P'];F=g['T'];foot,_,loc,core=domains(g);assert ah(loc)==q['actualFixedRegionNativeMaskSHA']and ah(core)==q['actualFixedCoreNativeMaskSHA']
 n=q['actualKnownNeutralSourceTopProfile'];origin=np.asarray(q['actualKnownNeutralProfileMeanCenterXYM']);z=np.array(n['actualStationsM']);a,b,c=controls(n['actualSupportXYBoundsM'],obs['actualSupportXYBoundsM'],origin)
 # Same exact C1 transition applied both, unit across four observed effective station positions.
 x=P[:,2];fade=smooth((x-BOUND[0])/(z[0]-BOUND[0]))*smooth((BOUND[1]-x)/(BOUND[1]-z[-1]))
 d=P[:,:2]-origin
 A=P.copy();A[loc,:2]+=(d[loc]*a[:,0]+a[:,1])*fade[loc,None]
 # Preserve endpoint derivative zero and interpolate observed coefficients with interior PCHIP slopes.
 s=PchipInterpolator(z,b,axis=0);m=s.derivative()(z);m[[0,-1]]=0.;cubic=CubicHermiteSpline(z,b,m,axis=0);qz=cubic(np.clip(x,z[0],z[-1]))
 v=cubic(np.linspace(z[0],z[-1],1001));assert np.all((1+v[:,:,0]>=.75)&(1+v[:,:,0]<=1.25))and abs(v[:,:,1]).max()<=.012
 B=P.copy();B[loc,:2]+=(d[loc]*qz[loc,:,0]+qz[loc,:,1])*fade[loc,None]
 assert all(np.array_equal(v[~loc],P[~loc])and np.array_equal(v[:,2],P[:,2])and np.isfinite(v).all()for v in(A,B))
 return A,B,{'actualA4CoefficientsSlopeOffset':a.tolist(),'actualB16PerStationSlopeOffset':b.tolist(),'actualBInteriorPchipEndpointZeroDerivatives':m.tolist(),'actualFitDesignDimensionlessCond':c,'actualSame16ScalarObservations':True,'actualBAdditionalControls':12,'actualBInterpolatedScaleRange':[float(1+v[:,:,0].min()),float(1+v[:,:,0].max())],'actualBInterpolatedOffsetMaxMM':float(abs(v[:,:,1]).max()*1000),'actualExactOutsideAndZ':True}
def main():
 subprocess.run(['sha256sum','-c','protocol.sha256'],cwd=D,check=True)
 q=json.loads((D/'neutral-qualification.json').read_text());s=json.loads((D/'observations/acquisition.json').read_text());assert s['actualSourceObservationQualification']['eligible'];g=load(raw(),target=False);assert not g['truth']and attrs(g)==q['actualOriginalNativeAttrs']
 n=observes(*[png(D/'neutral-observations'/f'neutral-{name}.png',q['actualKnownNeutralRasterSHA'][name])for name in('top','profile')]);t=observes(*[png(D/'observations'/f'Foot_Slim-{name}.png',s['actualOriginalSourceRasterSHA'][name])for name in('top','profile')]);assert n==q['actualKnownNeutralSourceTopProfile']and t==s['actualSourceObservedSupport']and qual(n,t)==s['actualSourceObservationQualification']
 st=time.monotonic();out=D/'frozen';out.mkdir(exist_ok=False);A,B,rec=fit_known(g,q,t);arms={}
 for a,v in [('A',A),('B',B)]:
  p=out/f'{a}-positions.npy';np.save(p,v,allow_pickle=False);assert np.array_equal(np.load(p),v);arms[a]={'actualPositionFileSHA':hf(p),'actualPositionArraySHA':ah(v),'actualMovedNativeV':int((np.linalg.norm(v-g['P'],axis=1)>.00005).sum())}
 r={'protocolSHA':hf(D/'protocol.md'),'actualOriginalNativeAttrs':attrs(g),'actualSourceAcquisitionSHA':hf(D/'observations/acquisition.json'),'originalTargetFieldNeverRequestedByFit':True,'actualControlReceipt':rec,'arms':arms,'elapsedS':time.monotonic()-st}
 wr(out/'freeze.json',r);print('actual candidate freeze',hf(out/'freeze.json'),rec,arms,flush=True)
if __name__=='__main__':main()
