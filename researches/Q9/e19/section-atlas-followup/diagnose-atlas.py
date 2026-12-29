"""Post-holdout diagnosis of real native geometry, no fitting/threshold change."""
from pathlib import Path
import json,hashlib,collections
import numpy as np
from scipy.spatial import cKDTree
D=Path(__file__).parent;O=Path('${ANIMAKE_ANNULUS_STUDY_ROOT}');E=D/'evaluation-new'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
J=lambda p:json.load(open(p));r=J(E/'result.json');rc=J(D/'eval-native-export.json')
atlas=np.load(D/'atlas-affine-chart-private.npz');ix=atlas['ringOffsets']
ring=np.searchsorted(ix[1:],np.arange(126),side='right')
source=np.load(O/'eval-private/true-native-patch.npz');ctx=np.load(O/'eval-private/true-native-context.npz')
nativeCu=source['nativeVertexIDs'][np.r_[source['cuff0'],source['cuff1']]];edges=collections.defaultdict(list)
for f0,f in enumerate(ctx['F']):
 for a,b in zip(f,np.roll(f,-1)):
  if a in nativeCu and b in nativeCu:edges[tuple(sorted((int(a),int(b))))].append(f0)
rim=[];ctxfaces=[]
for i,j in [(0,25),(25,36)]:
 for k in range(i,j):
  n=k+1 if k+1<j else i;rim.append((k,n));z=edges[tuple(sorted((int(nativeCu[k]),int(nativeCu[n]))))];assert len(z)==1;ctxfaces.append(z[0])
Y=np.vstack([np.load(O/'observation'/f'visible-{i}.npz')['P'] for i in range(6)])
Nobs=np.vstack([np.load(O/'observation'/f'visible-{i}.npz')['N'] for i in range(6)])
tree=cKDTree(Y)
def geom(P,F):
 t=P[F];N=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]);N/=np.maximum(np.linalg.norm(N,axis=1,keepdims=True),1e-30)
 ed=collections.defaultdict(list)
 for f0,f in enumerate(F):
  for a,b in zip(f,np.roll(f,-1)):ed[tuple(sorted((int(a),int(b))))].append(f0)
 return N,ed
rows={};witness={}
for state,raw in r['states'].items():
 rows[state]={}
 for k,v in raw.items():
  w=np.load(E/f'{k}-{state}-physical.npz');P,F=w['P'],w['F'];N,ed=geom(P,F);c0=rc['truth']if k=='source'else rc[k]
  cu=np.asarray(c0['cuff'],int)[np.argsort(c0['obs_cuff_ids'])];se=v['actualSeam']['all36ActualSeamAnglesDeg'];sw=[]
  for (i,j),z,q in zip(rim,ctxfaces,se):
   edge=tuple(sorted((int(cu[i]),int(cu[j]))));f=ed[edge];assert len(f)==1
   sw.append({'cuff':'proximal'if i<25 else 'distal','cuffStation':i,'edge':list(edge),'patchFace':f[0],'originalContextFace':int(ctx['nativeFaceIDs'][z]),'turnDeg':q,'restLocalMidpointMm':(np.load(E/f'{k}-rest-physical.npz')['P'][list(edge)].mean(0)*1000).tolist()})
  sw.sort(key=lambda x:-x['turnDeg']);internal=[]
  for edge,z in ed.items():
   if len(z)==2:
    ang=float(np.degrees(np.arccos(np.clip(N[z[0]]@N[z[1]],-1,1))))
    internal.append({'edge':list(edge),'faces':z,'turnDeg':ang,'rings':ring[list(edge)].tolist()if k!='source'else None})
  internal.sort(key=lambda x:-x['turnDeg'])
  assert np.isclose(internal[0]['turnDeg'],v['actualTopology']['actualInternalP95MaxDeg'][1],rtol=1e-9,atol=1e-8)
  selfp=w['selfPairs'];contact=w['contextPairs'];ctxid=w['contextOriginalIDs']
  pp=np.load(E/f'{k}-rest-physical.npz')['P'];selfw=[{'faces':[int(a),int(b)],'rings':[ring[F[a]].tolist(),ring[F[b]].tolist()]if k!='source'else None,'restLocalCentersMm':(pp[F[[a,b]]].mean(1)*1000).tolist()}for a,b in selfp]
  cx=[{'patchFace':int(a),'contextOriginalFace':int(ctxid[b]),'rings':ring[F[a]].tolist()if k!='source'else None,'restLocalCenterMm':(pp[F[a]].mean(0)*1000).tolist()}for a,b in contact]
  rows[state][k]={'seamP95':v['actualSeam']['p95'],'proximalP95':v['actualSeam']['proximalP95'],'distalP95':v['actualSeam']['distalP95'],'seamOver90':int(np.sum(np.array(se)>90)),'worstSeams':sw[:6],'worstInternalEdges':internal[:6],'internalOver90':sum(x['turnDeg']>90 for x in internal),'selfPairs':selfw,'contextPairs':cx}
  if k=='C'and state=='rest':
   cen=P[F].mean(1);d,ind=tree.query(cen);dot=np.einsum('ij,ij->i',Nobs[ind],N);ds,nn=tree.query(cen,k=8);al=np.einsum('nki,ni->nk',Nobs[nn],N);ok=((ds<=.008)&(al>=.20)).any(1)
   witness['finalActualNearestObservedNegativeNormals']=[{'face':int(j),'ringIDs':ring[F[j]].tolist(),'dot':float(dot[j]),'nearestMm':float(d[j]*1000),'alternateAlignedWithin8mm':bool(ok[j])}for j in np.flatnonzero(dot<0)]
   witness['finalActualFaceReverseSupport']=int(ok.sum());witness['finalActualUnqualifiedFaceIDs']=np.flatnonzero(~ok).tolist();witness['initialQualificationNearestNegativeCount']=J(D/'atlas-chart-qualification.json')['actualInitialNearestObservedNormalNegativeCount']
witness['scope']='Nearest actual source-visible sample normal can be opposite even for positive area; alternative nearby aligned support is not true matching topology. All physical seam and strict pair witnesses use real native P/F, source raw rim order and original context triangle IDs.'
out={'actualCandidateFreezeSHA256':sha(D/'C-freeze.sha256'),'actualNewHeldResultSHA256':sha(E/'result.json'),'actualAllNativeStates':rows,'actualVisibleReverseNormalDiagnostic':witness}
(D/'atlas-diagnosis.json').write_text(json.dumps(out,indent=2)+'\n')
for s,q in rows.items():
 z=q['C']; print(s,'seamP95 prox dist',z['seamP95'],z['proximalP95'],z['distalP95'],'>90',z['seamOver90'],'worst seam',z['worstSeams'][0],'worst internal',z['worstInternalEdges'][0],'self',z['selfPairs'],'context',z['contextPairs'][:2])
print(witness)
