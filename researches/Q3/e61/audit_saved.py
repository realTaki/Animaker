"""Independent saved-output arithmetic/byte audit; no source decoder, fitting or rendering."""
from pathlib import Path
import hashlib,json,math,numpy as np
D=Path(__file__).resolve().parent;ROOT=D.parents[1]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def ah(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def read(n):return json.loads((D/n).read_text())
def faces(k):
 arr=[]
 for row in range(k-2):
  for a in range(7):
   b=(a+1)%7
   arr.append([row*7+a,row*7+b,(row+1)*7+a]);arr.append([row*7+b,(row+1)*7+b,(row+1)*7+a])
 for a in range(7):arr.append([(k-2)*7+a,(k-2)*7+(a+1)%7,(k-1)*7])
 return np.asarray(arr,dtype='<u2')
def calc():
 lock=read('prereg.json');verified=[rel for rel,h in lock['sourceAndCodeSHA256'].items()if sha(ROOT/rel)==h];assert len(verified)==len(lock['sourceAndCodeSHA256'])==16
 observed=read('observed-point-table.json');fit=read('fit-result.json');fr=read('candidate-freeze.json');table=read('fitted-point-table.json');j=read('result.json')
 assert fr['preregSHA256']==j['preregSHA256']==sha(D/'prereg.json')
 assert fr['observedPointTableSHA256']==sha(D/'observed-point-table.json') and fr['fitResultSHA256']==sha(D/'fit-result.json') and fr['fittedTableSHA256']==sha(D/'fitted-point-table.json') and j['candidateFreezeSHA256']==sha(D/'candidate-freeze.json') and j['actualBoardSHA256']==sha(D/'actual-held-board.jpg')
 assert len(observed['validCommonStationIndices'])==19 and all(observed['gates'].values())
 W=np.asarray(table['denseRowsWorldFloat32'],dtype='<f4');L=np.asarray(table['inferredDenseRowsLocalMM'],float);ts=np.asarray(table['s'])
 rb={}
 for name,c in fr['candidates'].items():
  ix=np.array(c['rowIDs']);P=np.concatenate((W[ix[:-1]].reshape(-1,3),W[ix[-1],:1]));F=faces(len(ix))
  assert ah(P)==c['physicalP_SHA256'] and ah(F)==c['physicalI_SHA256'] and len(P)==c['V'] and len(F)==c['T']
  deviations=[]
  for a,b in zip(ix[:-1],ix[1:]):
   for i in range(a+1,b):
    t=float((ts[i]-ts[a])/(ts[b]-ts[a]));deviations.append(float(np.linalg.norm(L[i]-((1-t)*L[a]+t*L[b]),axis=1).max()))
  v=max(deviations,default=0.);assert abs(v-c['maxSampledDenseRowDeviationMM'])<1e-10
  rb[name]={'rowCount':len(ix),'V':len(P),'T':len(F),'sampledDeviationMM':v,'exactRebuiltPAndI':True}
 native=j['physical']['native']['contact'];nh={tuple(x)for x in native['stableHostFaceIDs']};no={tuple(x)for x in native['stableOffRootHostFaceIDs']}
 absres={};vis=[x for x in j['held']if x['nativeOwnerPixels']>=100];assert len(vis)==6
 for a in ('dense','uniform','adaptive'):
  p=j['physical'][a];z=p['contact'];top=p['topology'];n=p['nativeSurface']
  newh={tuple(x)for x in z['stableHostFaceIDs']}-nh;newo={tuple(x)for x in z['stableOffRootHostFaceIDs']}-no
  assert len(newh)==z['newHostCount'] and len(newo)==z['newOffRootCount']
  iso=math.fsum(x['metrics'][a]['isolatedIoU']for x in j['held'])/len(j['held']);own=math.fsum(x['metrics'][a]['assembledOwnerIoU']for x in vis)/len(vis)
  assert abs(iso-j['absolute'][a]['heldIsolatedMeanIoU'])<1e-12 and abs(own-j['absolute'][a]['heldAssembledOwnerMeanIoU'])<1e-12
  g=[fit['converged'] and fit['trainRMSEMM']<=1.5,p['rootMaxErrorMM']<.001 and top['Euler']==1 and top['components']==1 and top['validSingleSevenEdgeBoundary'] and all(top[k]==0 for k in ('sameDirected','nonmanifold','degenerate','isolatedStrictSelf')),n['symmetricP95MM']<=2,p['tipErrorMM']<=2,iso>=.9 and not any(x['nativeIsolatedClipped']for x in j['held']),own>=.9 and len(vis)>=3,len(newh)==len(newo)==0]
  assert g==list(j['absolute'][a]['absGates'].values())
  absres[a]={'gates':g,'count':sum(g),'iso':iso,'owner':own,'p95':n['symmetricP95MM'],'newHost':len(newh),'newOffRoot':len(newo)}
 A,B,D0=absres['uniform'],absres['adaptive'],absres['dense'];u,b=rb['uniform'],rb['adaptive']
 rel=[u['rowCount']==b['rowCount'] and u['T']==b['T'] and b['rowCount']<=45,b['sampledDeviationMM']<=.35+1e-9 and u['sampledDeviationMM']>1e-9 and b['sampledDeviationMM']<=.75*u['sampledDeviationMM'],B['iso']>=D0['iso']-.01 and B['owner']>=D0['owner']-.01 and B['p95']<=D0['p95']+.35,B['iso']>=A['iso']-.005 and B['owner']>=A['owner']-.005 and B['p95']<=A['p95']+.1,B['newHost']==B['newOffRoot']==0]
 assert rel==list(j['comparativeGates'].values()) and sum(rel)==3 and not j['strictAcceptance']
 return {'scope':'Independent saved-output arithmetic, exact mesh-array rebuild from retained numeric table; no native source decode, refit or rerender','preregSHA256':sha(D/'prereg.json'),'verifiedPrelockedDependencies':len(verified),'frozenResultSHA256':sha(D/'result.json'),'meshRebuild':rb,'absoluteRecomputed':absres,'comparativeRecomputed':rel,'strictReject':True}
if __name__=='__main__':print(json.dumps(calc(),indent=2,allow_nan=False))
