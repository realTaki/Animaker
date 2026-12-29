"""Actual known host source to independent accessory predictions, no native pin target shape fields read."""
from source_model import *
import subprocess
if __name__=='__main__':
 subprocess.run(['sha256sum','-c','protocol.sha256'],cwd=D,check=True)
 raw,tx=raw_source();g=load_known(raw);p=g['C_hairpin']['P'];h=g['Hair_front'];H,I=h['P'],h['T']
 qual=json.loads((D/'source-qualification.json').read_text());anchors=json.loads((D/'neutral-anchor-recipe-private.json').read_text());assert sha(json.dumps(anchors,sort_keys=True).encode())==qual['actualNeutralAnchorRecipeSHA']
 assert ah(p)==qual['nativeNeutralHairpinSHA'] and ah(H)==qual['nativeHostNeutralSHA'];assert len(p)==16 and len(g['C_hairpin']['T'])==24
 for name in ('C_hairpin','Hair_front'):
  for key in KEYS:
   v=g[name]['sparse'][key];z=qual['actualSourceShapeMetadataNoPinDeltaRead'][name][key];assert v['rowSHA']==z['sourceIndicesSHA']and v['rowCount']==z['nativeAuthorSparseRowCount']and all(x==100. for x in v['fullWeights'])
 for a in qual['actualKnownNeutralAttachmentSupport']:
  assert a['neutralClosestHostDistMMMinMedianMax'][2]<=20 and a['neutralHostAnchorSingularValuesMM'][-1]>=5 and a['nativeUniqueClosestTriangles']>=4 and a['nativeAccessoryV']==8
  for key,z in a['actualHostInputEndpoints'].items():assert z['actualKnownHostMovedAnchorCountGT1mm']>=6 and z['knownHostEndpointAnchorSingularValuesMM'][-1]>=5 and ah(h['knownHost'][key])==z['actualKnownHostShapeDeltaSHA']
 center=(p.min(0)+p.max(0))/2;max_move=max(c['actualHostInputEndpoints'][k]['actualKnownHostAnchorMotionMMMinMedianMax'][2]for c in qual['actualKnownNeutralAttachmentSupport']for k in KEYS)/1000
 span=max(.18,float(np.ptp(p,axis=0).max())*4+2*max_move);out=D/'frozen';out.mkdir(exist_ok=False);cases={}
 for key in KEYS:
  A=p.copy();B=p.copy();rows=[]
  for j,a in anchors.items():
   ix=np.asarray(a['pinVertexRows']);f=np.asarray(a['hostTriangleIDs']);w=np.asarray(a['nativeNeutralBarycentric']);X=np.einsum('ni,nij->nj',w,H[I[f]]);Y=np.einsum('ni,nij->nj',w,(H+h['knownHost'][key])[I[f]])
   cx,cy,rot,sv=kabsch(X,Y)
   A[ix]=p[ix]+(cy-cx);B[ix]=(p[ix]-cx)@rot+cy
   rows.append({'nativePart':j,'sourceAnchorCount':len(ix),'AAnchorRMSMM':float(np.sqrt(np.mean(np.sum(((X+cy-cx)-Y)**2,axis=1)))*1000),'BAnchorRMSMM':float(np.sqrt(np.mean(np.sum((((X-cx)@rot+cy)-Y)**2,axis=1)))*1000),'inferredRotationDeg':float(np.degrees(Rotation.from_matrix(rot.T).magnitude())),'properRotationDet':float(np.linalg.det(rot)),'covSingularValuesM2':sv.tolist(),'sameInputHostAnchorRows':True})
  rec={'hostActualAuthorInputSHA':ah(h['knownHost'][key]),'parts':rows}
  for arm,x in (('A',A),('B',B)):
   fn=out/f'{key}-{arm}-P.npy';np.save(fn,x);rec[arm]={'PFileSHA':hfile(fn),'nativeSourceNeutralPredictedPArraySHA':ah(x),'candidateVertexCount':len(x)}
  cases[key]=rec
 result={'actualOriginalSourceFBXSHA':sha(raw),'actualOriginalArchiveSHA':hfile(Z),'sourceInputNeutralAttributeIdentity':{k:digest(v)for k,v in g.items()},'sourceActualTextureSHA':[sha(x)for x in tx],'sourceQualificationSHA':hfile(D/'source-qualification.json'),'actualNeutralAnchorRecipeSHA':qual['actualNeutralAnchorRecipeSHA'],'fixedLocalCenter':center.tolist(),'fixedLocalSpan':span,'actualHeadContextParts':list(SCENE),'cases':cases,'protocolSHA':hfile(D/'protocol.md'),'targetPinShapeDisplacementAndActualOffPoseNotRead':True}
 wr(out/'freeze.json',result);print('freezeSHA',hfile(out/'freeze.json'));print({k:v['parts']for k,v in cases.items()})
