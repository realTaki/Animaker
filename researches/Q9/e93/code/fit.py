"""Same actual sparse source top mask observations, wrist-anchored affine vs additional anatomical digit controls."""
from model import *
import subprocess,time
def png(p,expected):
 assert hf(p)==expected;x=np.asarray(Image.open(p));assert x.shape==(N,N)and np.all(np.isin(x,[0,255]));return x>0
def affine(q,obs):
 a=np.asarray(q['actualKnownNeutralTopObservation']['actualTopObservedXZ']);b=np.asarray(obs['actualTopObservedXZ']);w=np.asarray(q['actualFixedWristAnchorXZ'])
 X=(a-w)*wristfade(a[:,0])[:,None];v=b-a
 # Palm bounds at fixed image column supply lateral Z support only, never longitudinal material point correspondence.
 cx,rx,rankx,sx=np.linalg.lstsq(X[:5],v[:5,0],rcond=None);cz,rz,rankz,sz=np.linalg.lstsq(X,v[:,1],rcond=None);K=np.column_stack((cx,cz));assert rankx==rankz==2
 sg=np.linalg.svd(np.eye(2)+K,compute_uv=False);assert min(sg)>=.85 and max(sg)<=1.15 and np.linalg.det(np.eye(2)+K)>0
 pred=a+X@K;res=(b-pred)[:5];assert np.linalg.norm(res,axis=1).max()<=.003
 return w,K,pred,res,{'actualAffineDesignCondX':float(np.linalg.cond(X[:5])),'actualAffineDesignCondZ':float(np.linalg.cond(X)),'actualGlobalAffineTransform':(np.eye(2)+K).tolist(),'actualAffineSingularValues':sg.tolist(),'actualGlobalAffineDeterminant':float(np.linalg.det(np.eye(2)+K)),'actualObservedLandmarkRank':[int(rankx),int(rankz)],'actualSame14ObservationScalars':True,'actualA4GlobalControls':True,'actualBExtra10TipResidualScalars':res.tolist(),'actualMaxDigitResidualMM':float(np.linalg.norm(res,axis=1).max()*1000),'actualKnownWristAnchorXZ':w.tolist()}
def fit_known(g,q,obs):
 groups,meta,skin=memberships(g);assert skin==q['actualLocalNativeSkinQualification']
 for k,v in meta.items():assert all(v[x]==q['actualKnownDigitSourceMetadata'][k][x]for x in v)
 p=g['P'];loc=p[:,0]>WRIST[0];X=p[:,[0,2]];fade=wristfade(p[:,0]);w,K,pred,res,rec=affine(q,obs)
 global_delta=((X-w)@K)*fade[:,None]
 A=p.copy();A[loc,0]+=global_delta[loc,0];A[loc,2]+=global_delta[loc,1];B=A.copy();delta=np.zeros_like(X)
 a=np.asarray(q['actualKnownNeutralTopObservation']['actualTopObservedXZ'])
 for i,k in enumerate(DIGITS):
  v=q['actualKnownDigitSourceMetadata'][k];root=np.asarray(v['knownRootWeightedCentroidXZ']);axis=np.asarray(v['knownDigitAxisXZ']);length=float((a[i]-root)@axis);assert length>.015
  t=((X-root)@axis)/length;phi=smooth(t)*fade*groups[k];delta[loc]+=phi[loc,None]*res[i]
 B[loc,0]+=delta[loc,0];B[loc,2]+=delta[loc,1]
 assert all(np.array_equal(z[~loc],p[~loc])and np.array_equal(z[:,1],p[:,1])and np.isfinite(z).all()for z in (A,B))
 rec['actualExactOriginalYAndOutsideWrist']=True;rec['actualLocalDigitResidualAffectedV']=int((np.linalg.norm(delta,axis=1)>.00005).sum());return A,B,rec
def main():
 subprocess.run(['sha256sum','-c','protocol.sha256'],cwd=D,check=True);q=json.loads((D/'neutral-qualification.json').read_text());s=json.loads((D/'observations/acquisition.json').read_text());assert s['actualTargetObservationQualification']['eligible'];g=load(raw(),target=False);assert not g['truth']and attrs(g)==q['actualOriginalNativeAttrs']
 n=top_observe(png(D/'neutral-observations/Hand-neutral-top.png',q['actualKnownNeutralTopPNGSHA']),q['actualKnownDigitSourceMetadata']);o=top_observe(png(D/'observations/Hand_M-top.png',s['actualOriginalSourceTopPNGSHA']),q['actualKnownDigitSourceMetadata']);assert n==q['actualKnownNeutralTopObservation']and o==s['actualObservedSupport']and observed_qualification(n,o)==s['actualTargetObservationQualification']
 out=D/'frozen';out.mkdir(exist_ok=False);start=time.monotonic();A,B,rec=fit_known(g,q,o);arms={}
 for a,z in [('A',A),('B',B)]:
  p=out/f'{a}-positions.npy';np.save(p,z,allow_pickle=False);assert np.array_equal(np.load(p),z);arms[a]={'actualNativePositionFileSHA':hf(p),'actualNativePositionArraySHA':ah(z),'actualMovedNativeV':int((np.linalg.norm(z-g['P'],axis=1)>.00005).sum())}
 v={'protocolSHA':hf(D/'protocol.md'),'actualOriginalSourceAttrs':attrs(g),'actualSourceAcquisitionSHA':hf(D/'observations/acquisition.json'),'nativeTargetShapeNeverRequestedByFit':True,'actualControlReceipt':rec,'arms':arms,'elapsedS':time.monotonic()-start}
 wr(out/'freeze.json',v);print('actual freeze',hf(out/'freeze.json'),rec,arms,flush=True)
if __name__=='__main__':main()
