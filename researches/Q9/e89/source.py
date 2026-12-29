"""Read-only actual authorized native source semantics and source layout from e61."""
from pathlib import Path
from collections import Counter
import numpy as np,hashlib,json,sys,struct,importlib.util
D=Path(__file__).resolve().parent
R=Path('ANIMAKE_LOCAL_PATHS/e89/p001')
P=Path('ANIMAKE_LOCAL_PATHS/e89/p010')
sp=importlib.util.spec_from_file_location('source61',P);s61=importlib.util.module_from_spec(sp);sp.loader.exec_module(s61)
H=lambda x:hashlib.sha256(x).hexdigest();S=lambda p:H(Path(p).read_bytes());digest=lambda a:H(np.ascontiguousarray(a).tobytes())
def J(p):return json.loads(Path(p).read_text())
def dump(p,v):
 with Path(p).open('x')as f:json.dump(v,f,indent=2,allow_nan=False);f.write('\n')
def cfg():return J(D/'source-config.json')
def refs(d):
 for m in d['meshes']:
  for p in m['primitives']:
   yield p,'indices'
   for k in p['attributes']:yield p['attributes'],k
   for t in p.get('targets',[]):
    for k in t:yield t,k
 for a in d['animations']:
  for x in a['samplers']:yield x,'input';yield x,'output'
 for x in d['skins']:yield x,'inverseBindMatrices'
def views(acc):
 v=[]
 if 'bufferView'in acc:v.append(acc['bufferView'])
 if 'sparse'in acc:
  for k in ('indices','values'):v.append(acc['sparse'][k]['bufferView'])
 return v
def original(role):
 p,z=s61.source(role);d=z['d'];pr=z['pr'];names=p.morph_names(z['node']);assert len(names)==len(set(names))==98
 selected=cfg()['controlNames'];assert len(selected)==len(set(selected))==40 and set(selected)<=set(names)
 a=Counter(o[k]for o,k in refs(d));cache={}
 for i,t in enumerate(pr['targets']):
  assert set(t)=={'POSITION','NORMAL'}
  for k,idx in t.items():
   x=d['accessors'][idx];assert x['componentType']==5126 and x['type']=='VEC3'and x['count']==len(z['W']) and not x.get('normalized',False)
   v=p.array(idx);assert v.shape==(len(z['W']),3)and np.isfinite(v).all()
   cache[(i,k)]=v
 selidx=[names.index(k)for k in selected];accids=[pr['targets'][i][k]for i in selidx for k in ('POSITION','NORMAL')]
 vi=[x for i in accids for x in views(d['accessors'][i])]
 assert len(accids)==len(set(accids))==80 and all(a[i]==1 for i in accids) and len(vi)==len(set(vi)) 
 assert len(z['F'])==s61.SIZE[role][2] and len(z['first'])==s61.SIZE[role][1]
 # Source helper checks known whole layout, view refs and source-only exact lineage.
 return p,z,names,selidx,accids,vi,cache
def source_rows(role):
 p,z,names,ix,ac,vi,cache=original(role);d=z['d'];rank=cfg()['rank'];G=cfg()['sourceQual'];first=z['first'];inv=z['inv'];rest=z['rest'];N=len(rest);rows=[]
 for i in ix:
  x=cache[(i,'POSITION')];n=cache[(i,'NORMAL')];u=x[first];err=np.linalg.norm(x-u[inv],axis=1);pp=np.linalg.norm(u,axis=1)*1000;nn=np.linalg.norm(n,axis=1)
  active=pp>G['activePositionMagnitudeMm'];tot=np.count_nonzero(active)
  rows.append({'name':names[i],'actualOriginalMorphIndex':i,'actualOriginalPAccessor':z['pr']['targets'][i]['POSITION'],'actualOriginalNAccessor':z['pr']['targets'][i]['NORMAL'],'rawPSHA256':digest(x.astype('<f4')),'rawNSHA256':digest(n.astype('<f4')),'actualPMaxMm':float(pp.max()),'actualPWholeRMSMm':float(np.sqrt(np.mean(pp**2))),'actualActivePhysicalVerts':int(tot),'actualActivePMeanMm':float(pp[active].mean())if tot else None,'actualNDeltaMax':float(nn.max()),'actualNDeltaWholeRMS':float(np.sqrt(np.mean(nn**2))),'sourcePhysicalDuplicateDeltaMaxM':float(err.max())})
 payload=sum(d['bufferViews'][j]['byteLength']for j in vi);basis=rank*N*24;coef=rank*len(ix)*4
 meshes=d['meshes'];owners=d['nodes'];defaults=[x.get('weights',[])for x in meshes+owners];wchan=[c for a0 in d['animations']for c in a0['channels']if c['target']['path']=='weights']
 checks={'actual_unique_selected_80_accessor_payloads':len(ac)==80 and len(vi)==len(set(vi)), 'all_selected_controls_supported':all(r['actualActivePhysicalVerts']>=G['minimumTrueActivePhysicalVertsPerControl']for r in rows),'duplicate_physical_Pdelta_consistent':all(r['sourcePhysicalDuplicateDeltaMaxM']<=G['nativePhysicalDuplicateMorphDeltaMaxM']for r in rows),'native_no_weight_channel_or_nonzero_default':not wchan and all(not any(x)for x in defaults),'logical_fixed_rank10_dense_basis_plus_map_break_even':(payload-basis-coef)/payload>=G['minimumPayloadSavingFraction']}
 return {'sourceHashes':s61.PINS[role],'actualSourceNativeBytes':s61.paths(role)['native'].stat().st_size,'actualRawVerts':N,'actualPhysicalVerts':len(first),'actualSourceT':len(z['F']),'actualOriginalFaceIdentitySHA256':digest(z['F'].astype('<i8')),'actualOriginalAllMorphNames':names,'actualOriginalMorphCount':98,'actualSelectedControls':len(ix),'actualNonselectedMorphCount':98-len(ix),'actualSelectedOriginalAccessorIDs':ac,'actualSelectedOriginalViewIDs':vi,'actualOriginalViewCount':len(d['bufferViews']),'actualSelectedOriginalPayloadBytes':payload,'theoreticalDenseRank10BasisBytes':basis,'logicalF32ControlMapBytes':coef,'theoreticalSelectedPayloadSavingFraction':(payload-basis-coef)/payload,'actualSourceDefaultsAllZeroOrAbsent':all(not any(x)for x in defaults),'actualSourceWeightAnimationChannelCount':len(wchan),'actualNativeClips':[(x['name'],p.clip_length(x['name']))for x in d['animations']],'nativeJoints':len(d['skins'][0]['joints']),'actualSourceControlRows':rows,'sourceChecks':checks,'qualified':all(checks.values())}
