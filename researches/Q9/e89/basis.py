"""One frozen source-known rank10 A/B representation; candidate before any endpoint or held scoring."""
from source import *
from copy import deepcopy
import time
def lock(key):
 for l in (D/key).read_text().splitlines():
  h,p=l.split(maxsplit=1);assert S(D/p)==h
def pack(d,b):
 j=json.dumps(d,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode();j+=b' '*(-len(j)%4);b+=b'\0'*(-len(b)%4)
 return struct.pack('<4sII',b'glTF',2,28+len(j)+len(b))+struct.pack('<II',len(j),0x4e4f534a)+j+struct.pack('<II',len(b),0x004e4942)+b
def blobmap(d,b):
 return {i:b[v['byteOffset']:v['byteOffset']+v['byteLength']]for i,v in enumerate(d['bufferViews'])}
def rebase_view_refs(a,m):
 if isinstance(a,dict):
  for k,v in list(a.items()):
   if k=='bufferView':a[k]=m[v]
   else:rebase_view_refs(v,m)
 elif isinstance(a,list):
  for v in a:rebase_view_refs(v,m)
def candidate(role,arm):
 t=time.perf_counter();c=J(D/'held-config.json');rank=c['rank'];equiv=c['normalEquivalenceM'];clamp=c['controlWeightClamp']
 p,z,names,ix,ac,vi,cache=original(role);doc,blob=s61.unpack(s61.paths(role)['native']);assert doc==z['d']
 N=len(z['W']);x=np.stack([np.concatenate((cache[(i,'POSITION')].reshape(-1),equiv*cache[(i,'NORMAL')].reshape(-1)))for i in ix])
 norms=np.linalg.norm(x,axis=1);assert np.all(norms>0)
 w=np.ones(len(ix))if arm=='A'else np.clip(np.median(norms)/norms,*clamp);assert arm in ('A','B')
 xx=x*w[:,None];gram=xx@xx.T;lam,U=np.linalg.eigh(gram);ord=np.argsort(lam)[::-1][:rank];v=(U[:,ord].T@xx)/np.sqrt(lam[ord])[:,None];assert lam[ord].min()>0 and np.max(abs(v@v.T-np.eye(rank)))<1e-8
 for j in range(rank):
  if v[j,int(np.argmax(abs(v[j]))) ]<0:v[j]*=-1
 coeff=x@v.T;scale=abs(coeff).max(0);assert np.all(scale>0)
 C=(coeff/scale).astype('<f4');b=(v*scale[:,None]);P=b[:,:N*3].reshape(rank,N,3).astype('<f4');NN=(b[:,N*3:]/equiv).reshape(rank,N,3).astype('<f4')
 assert np.isfinite(P).all()and np.isfinite(NN).all()and np.isfinite(C).all()
 # Preserve exact original physical duplicate P mapping in the emitted basis.
 assert np.array_equal(P,P[:,z['first']][:,z['inv']])
 bn=[f'physique_basis_{j:02d}'for j in range(rank)];assert not set(bn)&set(names)
 B=deepcopy(doc);origA=doc['accessors'];origV=doc['bufferViews'];ob=blobmap(doc,blob)
 keepA=[i for i in range(len(origA))if i not in set(ac)];keepV=[i for i in range(len(origV))if i not in set(vi)]
 am={k:i for i,k in enumerate(keepA)};vm={k:i for i,k in enumerate(keepV)};ret=[i for i in range(98)if i not in set(ix)]
 B['accessors']=[deepcopy(origA[i])for i in keepA];B['bufferViews']=[deepcopy(origV[i])for i in keepV];m=B['meshes'][0];m['primitives'][0]['targets']=[deepcopy(doc['meshes'][0]['primitives'][0]['targets'][i])for i in ret]
 assert not any(m.get('weights',[])) and not any(x.get('weights')for x in B['nodes'])
 m['weights']=[0.0]*(len(ret)+rank);m['extras']['targetNames']=[names[i]for i in ret]+bn
 for a in B['accessors']:rebase_view_refs(a,vm)
 for a in B['images']:rebase_view_refs(a,vm)
 for o,k in refs(B):o[k]=am[o[k]]
 bb=bytearray()
 for j in sorted(keepV,key=lambda j:origV[j]['byteOffset']):
  bb+=b'\0'*(-len(bb)%4);vv=B['bufferViews'][vm[j]];vv['byteOffset']=len(bb);bb+=ob[j]
 def add(a,position):
  bb.extend(b'\0'*(-len(bb)%4));vi0=len(B['bufferViews']);B['bufferViews'].append({'buffer':0,'byteOffset':len(bb),'byteLength':a.nbytes,'target':34962});bb.extend(a.tobytes())
  desc={'componentType':5126,'count':N,'type':'VEC3','bufferView':vi0}
  if position:desc.update(min=a.min(0).astype(float).tolist(),max=a.max(0).astype(float).tolist())
  i=len(B['accessors']);B['accessors'].append(desc);return i
 for j in range(rank):m['primitives'][0]['targets'].append({'POSITION':add(P[j],True),'NORMAL':add(NN[j],False)})
 B['buffers'][0]['byteLength']=len(bb);out=pack(B,bytes(bb));f=D/'candidates'/f'{role}-{arm}.glb'
 with f.open('xb')as fp:fp.write(out)
 mapping={'schema':'linear-physique-basis-v1','role':role,'arm':arm,'sourceSHA256':s61.PINS[role]['native'],'basisNames':bn,'coefficients':{names[i]:C[j].astype(float).tolist()for j,i in enumerate(ix)},'passThroughNames':[names[i]for i in ret]}
 mf=D/'candidates'/f'{role}-{arm}-map.json'
 with mf.open('x')as fp:fp.write(json.dumps(mapping,separators=(',',':'),allow_nan=False)+'\n')
 sd,rb=s61.unpack(f);assert sd==B
 # Independent readback original retained views and descriptors under inverse mapping.
 invA={v:k for k,v in am.items()};invV={v:k for k,v in vm.items()};rbl=blobmap(sd,rb);assert all(rbl[vm[j]]==ob[j]for j in keepV)
 for j in keepV:
  vv=deepcopy(sd['bufferViews'][vm[j]]);vv['byteOffset']=origV[j]['byteOffset'];assert vv==origV[j]
 for j in keepA:
  aa=deepcopy(sd['accessors'][am[j]]);rebase_view_refs(aa,invV);assert aa==origA[j]
 # Restore original known schema from actually decoded candidate references,
 # adding removed fields from original only where explicitly selected.
 restored=deepcopy(sd);rm=restored['meshes'][0];rm['primitives'][0]['targets']=rm['primitives'][0]['targets'][:len(ret)]
 for o,k in refs(restored):o[k]=invA[o[k]]
 for im in restored['images']:rebase_view_refs(im,invV)
 retained_targets=rm['primitives'][0]['targets'];assert retained_targets==[doc['meshes'][0]['primitives'][0]['targets'][j]for j in ret]
 rm['primitives'][0]['targets']=doc['meshes'][0]['primitives'][0]['targets'];rm['extras']['targetNames']=names;rm['weights']=doc['meshes'][0]['weights']
 restored['accessors']=origA;restored['bufferViews']=origV;restored['buffers']=doc['buffers'];assert restored==doc
 s61.inspect_layout(sd,rb)
 g=s61.PosedGLB(f);gc=s61.PosedGLB(s61.paths(role)['native'])
 assert g.morph_names(z['node'])==mapping['passThroughNames']+bn
 for j in keepA:assert np.array_equal(g.array(am[j]),gc.array(j))
 for j,t0 in enumerate(sd['meshes'][0]['primitives'][0]['targets'][-rank:]):
  assert np.array_equal(g.array(t0['POSITION']),P[j]) and np.array_equal(g.array(t0['NORMAL']),NN[j])
 assert np.array_equal(np.asarray(list(J(mf)['coefficients'].values()),'<f4'),C) and S(s61.paths(role)['native'])==s61.PINS[role]['native']
 whole=s61.paths(role)['native'].stat().st_size;ms=mf.stat().st_size;fs=f.stat().st_size
 return {'sourceSHA256':s61.PINS[role]['native'],'candidateSHA256':S(f),'mapSHA256':S(mf),'sourceGLBBytes':whole,'actualCandidateGLBBytes':fs,'actualMapJSONBytes':ms,'actualCombinedBytesSaved':whole-fs-ms,'actualOriginalRetainedViewCount':len(keepV),'actualOriginalChangedRemovedViewCount':len(vi),'actualOriginalRetainedAccessorCount':len(keepA),'actualAllNonselectedOriginalViewsByteExact':True,'actualAllRetainedAccessorDescriptorsDecodedExact':True,'actualOtherSourceJSONRestoredExactly':True,'actualNonselectedMorphCount':len(ret),'actualNativeBasisCount':rank,'actualCandidateNativeMorphCount':len(ret)+rank,'actualRawBasisBytes':P.nbytes+NN.nbytes,'actualF32MapLogicalBytes':C.nbytes,'actualBasisNames':bn,'actualRetainedOriginalMorphNames':mapping['passThroughNames'],'actualAllBasisPReadbackHashes':[digest(a)for a in P],'actualAllBasisNReadbackHashes':[digest(a)for a in NN],'actualBasisCoefficientsF32SHA256':digest(C),'actualFixedControlWeightRoster':dict(zip(cfg()['controlNames'],w.tolist())),'actualNativeBasisPreparationWallSeconds':time.perf_counter()-t,'actualSelectedGramPositiveTopEigenvalues':lam[ord].tolist(),'actualBasisOrthonormalError':float(np.max(abs(v@v.T-np.eye(rank))))}
if __name__=='__main__':
 lock('prereg.sha256');lock('source-qualification.sha256');lock('source-dependencies.sha256');lock('run-dependencies.sha256')
 assert J(D/'qualification.json')['qualified'];(D/'candidates').mkdir(exist_ok=False);out={}
 for role in cfg()['roles']:
  out[role]={}
  for arm in ('A','B'):
   out[role][arm]=candidate(role,arm);print(role,arm,'actual candidate+map combined saved',out[role][arm]['actualCombinedBytesSaved'],flush=True)
 dump(D/'candidate-receipt.json',{'sourceQualificationSHA256':S(D/'qualification.json'),'preregSHA256':S(D/'prereg.sha256'),'roles':out})
