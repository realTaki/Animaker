from source import *
if __name__=='__main__':
 check_lock('qualification-lock.sha256');require(S(CLI)==EXPECTED_CLI,'official strict validator not pinned');out={}
 for role,v in SOURCE.items():
  p=v['path'];require(S(p)==v['sha'],'native source identity changed');raw=p.read_bytes();g,r,order,pad,unused=analyze(raw,role);d=g.doc;K=d['skins'];m=PosedGLB(p)
  cases=[x for x in cfg()['cases']if x['role']==role];require(len(cases)==7,'fixed seven per-role cases')
  for c in cases:
   if c['clip']:require(c['time']>=0 and c['time']<=m.clip_length(c['clip']),'missing usable actual native time')
   require(sum(n.get('name')==c['anchor']for n in d['nodes'])==1,'native camera source anchor not distinct')
   for name in c['morphs']:require(any(name in m.morph_names(i)for i,k,n,p in m.surfaces()),'actual source morph absent')
  native_t=sum(len(m.triangles(n,p))for i,k,n,p in m.surfaces());native_v=sum(d['accessors'][p['attributes']['POSITION']]['count']for i,k,n,p in m.surfaces())
  total=sum(x['actualViewBytes']for x in r);save=sum(x['actualViewBytes']for x in r if x['isRedundantPayload'])
  out[role]={'actualSourceSHA256':v['sha'],'actualSourceBytes':len(raw),'sourceOriginalBINBytes':d['buffers'][0]['byteLength'],'actualSourceSkinCount':len(K),'actualSourceMeshCount':len(list(m.surfaces())),'actualSourceNativeRawVertices':native_v,'actualSourceNativeTriangles':native_t,'actualSourceOriginalAccessors':len(d['accessors']),'actualSourceOriginalBufferViews':len(d['bufferViews']),'actualPreservedUnusedOriginalAccessorIDs':unused,'actualSourceZeroInterViewPaddingBytes':pad,'actualOriginalNativeClips':[(a['name'],m.clip_length(a['name']))for a in d['animations']],'actualSourceOriginalOrderedJointIDsSHA256':digest(np.asarray(K[0]['joints'],'<i8')),'actualOriginalOrderedSkinDomainExact':True,'actualOriginalSelectedExclusiveViewRoster':r,'actualOriginalIBMViewBytes':total,'actualTheoreticalRedundantIBMViewBytes':save,'actualOriginalSourceAllViewRefsKnown':True,'actualFreshNativePoseMetadataOnly':cases}
 dump(D/'qualification.json',{'scope':'Actual source-only all duplicate dedicated inverseBindMatrices byte-exact full ordered native skin domains, no candidate or held source pose/raster/strict validation. Distinct e33 palette changes skin/joint bindings; this preserves all IDs and all non-view semantics.','actualPinnedOfficialStrictValidatorBinarySHA256':EXPECTED_CLI,'roles':out,'qualified':True})
 print(json.dumps({role:{k:v for k,v in a.items()if k not in ('actualOriginalSelectedExclusiveViewRoster','actualFreshNativePoseMetadataOnly')}for role,a in out.items()},indent=2))
