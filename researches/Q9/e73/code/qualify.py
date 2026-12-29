"""Source-known neutral and support qualification only; no target author jacket displacement read or applied."""
from model import *
A,tex=raw();g=load(A,target=False);V,T,L,W=neutral_links(g);c=g['C_jacket'];center,span=camera(g,V);assert not c['shapes']
sr={};poses={n:v['P']for n,v in g.items()}
for name,k in [('body','SiroinoSotai_PC'),('inner','C_inner')]:
 x=L[name];v=g[k];sel=np.ones(len(V),bool)if name=='body'else W>0;checks={}
 for key in (None,*KEYS):
  z=(v['P'] if key is None else v['P']+v['shapes'][key])[x['f'][sel]];ar=np.linalg.norm(np.cross(z[:,1]-z[:,0],z[:,2]-z[:,0]),axis=1);assert np.all(ar>1e-14)
  checks[str(key)]={'sourceNativeNearestHostAnchorDoubleAreaMin':float(ar.min()),'actualSourceDegenerateAnchors':int((ar<=1e-14).sum())}
 sr[name]={'actualRestNativeNearestHostDistanceMMQuantile':(np.percentile(x['dist'],[0,25,50,75,95,100])*1000).tolist(),'actualSourceKnownAnchorSHA':{a:ah(z)for a,z in x.items()},'sourceConditioning':checks}
ds={}
for key in KEYS:
 a,b=(np.einsum('ni,nij->nj',L[s]['bary'],g[n]['shapes'][key][L[s]['f']])for s,n in [('body','SiroinoSotai_PC'),('inner','C_inner')]);v=np.linalg.norm(a[W>0]-b[W>0],axis=1)*1000
 ds[key]={'actualKnownHostFieldSignalRMSMM':float(np.sqrt(np.mean(v*v))),'actualKnownHostFieldSignalMaxMM':float(v.max()),'knownOriginalSourceHostDPSHA':{n:ah(g[n]['shapes'][key])for n in NAMES[:2]}}
qual={}
for y in YAWS:
 _,m,_,b=render(g,tex,poses,center,span,y,T);assert all(v['alphaNot255']==0 for v in b.values());qual[str(y)]={'actualSourceNeutralMainJacketWinningPixels':int(m.sum()),'actualOriginalSourceWinningTextureAlpha':b}
r={'actualSourceOriginalFBXSHA':sha(A),'actualSourceOriginalPatchArchiveSHA':hf(S/'private/Akane_1.1_patch.zip'),'actualOriginalSourceNativeAttributes':attrs(g),'actualTargetMainSourceV':len(V),'actualTargetMainSourceT':len(T),'actualOriginalMainTargetVSHA':ah(V),'actualOriginalMainTargetTSHA':ah(T),'actualKnownSourceHostQualification':sr,'actualBWeightPositiveV':int((W>0).sum()),'actualBWeightFullV':int((W==1).sum()),'actualBWeightFractionalV':int(((W>0)&(W<1)).sum()),'actualSourceNeutralHostWeightSHA':ah(W),'actualMaxInnerHostDistanceOnSwitchMM':float(L['inner']['dist'][W>0].max()*1000),'actualKnownNativeSourceHostFieldDifferences':ds,'actualSourceTextureSHA':{n:v['sha']for n,v in tex.items()},'actualNativeCameraCenter':center.tolist(),'actualNativeCameraSpan':span,'actualNeutralNativeViewQualification':qual,'scope':'Known source body/inner authored fields only; actual neutral jacket source geometry and named sparse metadata only. Earlier generic inventory instantiated target dP memory only for names/counts and neutral source support calculations; no target values used/inspected. Source qualification render only native original neutral context alpha check; no candidate or target shape pose.'}
wr(D/'source-qualification.json',r);print(hf(D/'source-qualification.json'));print({k:r[k]for k in ('actualTargetMainSourceV','actualTargetMainSourceT','actualBWeightPositiveV','actualBWeightFullV','actualBWeightFractionalV','actualMaxInnerHostDistanceOnSwitchMM','actualKnownNativeSourceHostFieldDifferences','actualNeutralNativeViewQualification')})
