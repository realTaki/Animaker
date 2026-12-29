from pathlib import Path
from collections import defaultdict,Counter
import sys,hashlib,json,time
import numpy as np
D=Path(__file__).parent;R=Path('${ANIMAKE_HISTORICAL_REPO_ROOT}');sys.path.insert(0,str(R/'base/qa'))
from posed_glb import PosedGLB
from native_skin_palette import NativeGLB,TYPE,WIDTH
S=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
dh=lambda a:hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
SOURCE={'Willow':{'path':R/'dist/willow/willow-wardrobe.glb','sha':'3a81d9959714a92691ab2fdb69aae35304d35587ec9a7019f0e108cb8414d751'},'Pilot':{'path':R/'dist/pilot/anime-pilot.glb','sha':'debe36af559354a29572f48dccbe0bfddf70018e7152dc8594b22494dd884ede'}}
def grouping(role):
 v=SOURCE[role];assert S(v['path'])==v['sha'];data=v['path'].read_bytes();ng=NativeGLB(data);g=PosedGLB(v['path']);d=g.doc;assert ng.doc==d
 ns=d['nodes'];parent={x:i for i,n in enumerate(ns)for x in n.get('children',[])};animated={c['target']['node']for a in d['animations']for c in a['channels']};uses=Counter(n['mesh']for n in ns if 'mesh'in n);groups=defaultdict(list);ex=Counter();allrows=[]
 for n,k,name,pr in g.surfaces():
    N=ns[n];m=d['meshes'][N['mesh']];mt=d['materials'][pr['material']];A=d['accessors'];tri=g.triangles(name,pr);T=len(tri);V=A[pr['attributes']['POSITION']]['count'];allrows.append({'node':n,'part':name,'actualV':V,'actualT':T})
    if n in animated:ex['direct mesh node animated']+=1;continue
    if pr.get('targets')or m.get('weights')or N.get('weights'):ex['native morph or weight owner']+=1;continue
    if 'skin'not in N:ex['not skinned']+=1;continue
    if N.get('children')or uses[N['mesh']]!=1 or len(m['primitives'])!=1 or pr.get('mode',4)!=4:ex['not exclusive single-owner leaf triangle mesh']+=1;continue
    if mt.get('alphaMode','OPAQUE')!='OPAQUE':ex['nonopaque']+=1;continue
    at={l:[A[i]['type'],A[i]['componentType'],A[i].get('normalized',False),d['bufferViews'][A[i]['bufferView']].get('byteStride',None)]for l,i in pr['attributes'].items()}
    if any(A[i].get('byteOffset',0)!=0 or d['bufferViews'][A[i]['bufferView']].get('byteStride',WIDTH[A[i]['type']]*np.dtype(TYPE[A[i]['componentType']]).itemsize)!=WIDTH[A[i]['type']]*np.dtype(TYPE[A[i]['componentType']]).itemsize for i in pr['attributes'].values()):ex['actual interleaved/nonzero-offset source attribute']+=1;continue
    sk=d['skins'][N['skin']];ib=g.array(sk['inverseBindMatrices']);sk_sig=[sk['joints'],sk.get('skeleton'),dh(ib)]
    sm={k:v for k,v in mt.items()if k!='name'}
    trs={k:v for k,v in N.items()if k in ('translation','rotation','scale','matrix')}
    key=json.dumps([sm,N.get('extras',{}),parent.get(n,-1),trs,at,sk_sig],sort_keys=True,separators=(',',':'))
    groups[key].append({'node':n,'part':name,'actualV':V,'actualT':T,'actualOriginalIndexComponentType':A[pr['indices']]['componentType'],'actualOriginalNativeIndexU32Hash':dh(tri.astype('<u4')),'actualOriginalSkin':N['skin'],'actualOriginalMaterial':pr['material']})
 multi=[];single=[]
 for key,rows in sorted(groups.items(),key=lambda kv:kv[1][0]['node']):
    if len(rows)<2:single.extend(rows);continue
    f=json.loads(key);vs=sum(x['actualV']for x in rows);assert vs<4294967295
    multi.append({'groupID':len(multi),'actualExactGroupingKeySHA256':hashlib.sha256(key.encode()).hexdigest(),'actualSameMaterialDescriptorExceptName':f[0],'actualNodeSemanticExtras':f[1],'actualSourceParentNode':f[2],'actualLocalTransformDescriptor':f[3],'actualOriginalAttributeLayout':f[4],'actualOrderedSkinJointsHash':dh(np.asarray(f[5][0],'<u4')),'actualSkeletonRoot':f[5][1],'actualSkinInverseBindHash':f[5][2],'actualOriginalV':vs,'actualOriginalT':sum(x['actualT']for x in rows),'sourceOwners':rows})
 n0=len(allrows);req=sum(len(v['sourceOwners'])-1 for v in multi)
 assert sum(ex.values())+len(single)+sum(len(x['sourceOwners'])for x in multi)==n0
 return {'actualSourceSHA256':v['sha'],'actualNativeSourceOwners':n0,'actualNativeSourceV':sum(x['actualV']for x in allrows),'actualNativeSourceT':sum(x['actualT']for x in allrows),'actualSourceMeshNodesAllNonsharedTriangleScope':True,'actualAllNativeSourceOwnerRows':allrows,'actualOriginalSourceKnownSkinnedMaterialLayoutValidated':True,'actualDisqualifiedSourceOwnersByReason':dict(ex),'actualEligibleSingletonOwners':single,'actualStructuralMultiGroups':multi,'actualStructuralSourceGroupedOwnerCount':sum(len(x['sourceOwners'])for x in multi),'actualStructuralPotentialDrawSavings':req,'actualStructuralPotentialDrawCount':n0-req,'actualStructuralPotentialDrawReductionFraction':req/n0}
if __name__=='__main__':
 r={'scope':'Exact native source-only structural qualification. Existing original materials compared every known shader field except label name only, actual unchanged owner extras and exact parent/TRS/morph/direct node animation exclusion, exact ordered skin joints/bind and original attribute layout. Original source full owner ranges retained. No merging, runtime render candidate or held observations.','roles':{a:grouping(a)for a in ('Willow','Pilot')}}
 (D/'structural-qualification-repaired.json').write_text(json.dumps(r,indent=2)+'\n')
 for role,v in r['roles'].items():print(role,v['actualNativeSourceOwners'],len(v['actualStructuralMultiGroups']),v['actualStructuralPotentialDrawSavings'],v['actualDisqualifiedSourceOwnersByReason'])
