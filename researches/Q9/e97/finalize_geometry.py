"""Known chart and measured profiles only, exact same raw boundary/rim extension, no source radial access."""
from pathlib import Path
import argparse,hashlib,json
import numpy as np
from scipy.sparse import csr_matrix,diags
from scipy.sparse.linalg import spsolve
from scipy.sparse.csgraph import shortest_path
p=argparse.ArgumentParser();p.add_argument('--input',required=True);p.add_argument('--config',required=True);p.add_argument('--fitdir',required=True);a=p.parse_args();H=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest();z=np.load(a.input);cfg=json.loads(Path(a.config).read_text());O=Path(a.fitdir);fit=json.loads((O/'profile-fit-receipt.json').read_text());rq=json.loads((O/'sample-request.json').read_text());smp=json.loads((O/'sample-output.json').read_text());assert H(Path(a.input))==fit['actualInputSHA256']==rq['inputSHA256']==smp['inputSHA256']
N=int(z['localVertexCount']);F=z['localF'];E=z['localE'];rim=z['rimLocal'];unknown=np.setdiff1d(np.arange(N),rim);assert N==128 and len(F)==213 and len(rim)==43 and len(unknown)==85
A=csr_matrix((np.ones(2*len(E)),(np.r_[E[:,0],E[:,1]],np.r_[E[:,1],E[:,0]])),shape=(N,N));L=(diags(np.asarray(A.sum(1)).ravel())-A).tocsr();dist=shortest_path(A,directed=False,unweighted=True,indices=rim).min(0);taper=np.exp(-(dist/cfg['boundaryTaperGraphSigma'])**2)
M=z['sourceKnownRestAffine'];knee=z['nativeKnee'];ank=z['nativeAnkle'];ys=z['localObservedY'];theta=z['localObservedAngle'];known=z['rimBindP']
def tbl(x,rows,col):
 n=len(rows);i=np.clip(np.searchsorted(rows[:,0],x,side='left')-1,0,n-2);t=np.clip((x-rows[i,0])/(rows[i+1,0]-rows[i,0]),0,1);h=rows[i+1,0]-rows[i,0]
 def slope(k):
  a=np.maximum(k-1,0);b=np.minimum(k+1,n-1);return (rows[b,col]-rows[a,col])/np.maximum(1e-9,rows[b,0]-rows[a,0])
 return rows[i,col]*(2*t**3-3*t*t+1)+h*slope(i)*(t**3-2*t*t+t)+rows[i+1,col]*(-2*t**3+3*t*t)+h*slope(i+1)*(t**3-t*t)
out={}
for arm in ('A','B'):
 assert fit['arms'][arm]['qualified'];profile=np.asarray(rq['arms'][arm]['profile']);ks=np.asarray(rq['arms'][arm]['nonelliptic']);assert np.min(profile[:,1:4])>0
 bone=ank+(ys[:,None]-ank[1])/(knee[1]-ank[1])*(knee-ank);dx=tbl(ys,profile,4);rx=tbl(ys,profile,1);rf=tbl(ys,profile,2);rb=tbl(ys,profile,3);assert np.min(np.r_[rx,rf,rb])>0
 co=np.cos(theta);si=np.sin(theta);k=np.where(co>0,tbl(ys,ks,1),tbl(ys,ks,2)) if arm=='B' else np.zeros(N);fac=1+np.clip(k,-cfg['maxKAbs'],cfg['maxKAbs'])*np.sin(2*theta)**2
 expected=bone.copy();expected[:,0]+=dx+si*rx*fac;expected[:,1]=ys;expected[:,2]+=co*np.where(co>0,rf,rb)*fac
 world=np.asarray(smp['arms'][arm]['actualKnownChartWorldPoints'],float);err=float(np.linalg.norm(world-expected,axis=1).max());griderr=smp['arms'][arm]['actualExistingGridSamplerParityMaxM'];assert err<=1e-9 and griderr<=1e-9
 raw=np.linalg.solve(M[:,:3,:3],(world-M[:,:3,3])[...,None])[...,0];delta=known-raw[rim];maxrim=float(np.linalg.norm(delta,axis=1).max()*1000)
 qualify=maxrim<=cfg['maxRimCorrectionMm'];r=np.zeros((N,3));r[rim]=delta;r[unknown]=spsolve(L[unknown][:,unknown],-L[unknown][:,rim]@delta);candidate=raw+r*taper[:,None];candidate[rim]=known
 out[arm]={'actualExistingSamplerParityMaxM':griderr,'actualPinnedFigureToSupportFormulaMaxMismatchM':err,'actualKnownRimFieldBeforeCorrectionMaxMm':maxrim,'actualMaxBoundaryCorrectionMm':float(np.linalg.norm(r*taper[:,None],axis=1).max()*1000),'actualHardRimExact':bool(np.array_equal(candidate[rim],known)),'qualified':bool(qualify)}
 if qualify and np.isfinite(candidate).all():
  f=O/f'{arm}-geometry.npz';np.savez_compressed(f,P=candidate,localF=F);out[arm]['actualGeometrySHA256']=H(f)
 print(arm,out[arm],flush=True)
with (O/'geometry-receipt.json').open('x')as f:json.dump({'arms':out,'actualInputSHA256':H(a.input),'actualProfileFitReceiptSHA256':H(O/'profile-fit-receipt.json'),'actualSampleRequestSHA256':H(O/'sample-request.json'),'actualSampleOutputSHA256':H(O/'sample-output.json')},f,indent=2);f.write('\n')
assert all(x['qualified']for x in out.values()),'Known source rim correction above predeclared bound; stop no native candidate.'
