"""Known source-only neutral, actual original known unilateral fields and original bilateral metadata qualification."""
from model import *
a=raw();g=load(a);q=g['clothes'];b=g['Body'];rows={};groups=collections.defaultdict(list)
for k in FAMILIES:
 l,r=q['known'][k+'_L'],q['known'][k+'_R'];la=np.linalg.norm(l,axis=1)>.00005;ra=np.linalg.norm(r,axis=1)>.00005;eq=known_overlap(l,r);ov=eq&la&ra
 assert ov.sum()==2 and np.linalg.norm(l[ov],axis=1).max()>=.005
 z={'knownLeftFieldSHA':ah(l),'knownRightFieldSHA':ah(r),'leftActiveV':int(la.sum()),'rightActiveV':int(ra.sum()),'exactCommonNonzeroV':int(eq.sum()),'significantCommonV':int(ov.sum()),'actualKnownOverlapMaxMM':float(np.linalg.norm(l[ov],axis=1).max()*1000),'exactCommonIndicesSHA':ah(np.flatnonzero(eq)),'significantCommonIndicesSHA':ah(np.flatnonzero(ov)),'actualOriginalBilateralClothesMetadata':q['meta'][k],'actualOriginalBilateralBodyMetadata':b['meta'][k]}
 rows[k]=z;groups[(ah(l),ah(r))].append(k)
assert list(groups.values())==[[TARGETS[0]],list(FAMILIES[1:])]
targets={}
for k in TARGETS:
 l,r=q['known'][k+'_L'],q['known'][k+'_R'];eq=known_overlap(l,r);ov=eq&(np.linalg.norm(l,axis=1)>.00005);ff=ov[q['T']].any(1)
 cc=components(q['P'],q['F']);owners=[c for c in cc if set(np.flatnonzero(ov))&set(c['rawVIndices'])];assert len(owners)==1
 iso=np.all(np.isin(q['T'],owners[0]['rawVIndices']),axis=1);assert np.array_equal(np.flatnonzero(iso)[np.isin(np.flatnonzero(iso),np.flatnonzero(ff))],np.flatnonzero(ff))
 cam=local_camera(q,ov);ids=np.flatnonzero(ff)+len(b['T']);v=[]
 for y in DEV:
  _,h,_=scene_render(g,b['P'],q['P'],y,cam['center'],cam['span']);_,hi,_=scene_render(g,b['P'],q['P'],y,cam['center'],cam['span'],iso)
  v.append({'yaw':y,'knownNeutralAssembledIncidentFacePixels':visible(h,ids),'knownNeutralIsolatedActualOwnerIncidentFacePixels':visible(hi,ids)})
 t={'actualSourceIncidentRawT':int(ff.sum()),'actualSourceIncidentNativeFaceIDSHA':ah(np.flatnonzero(ff)),'actualKnownOwnerRawV':int(len(owners[0]['rawVIndices'])),'actualOwnerT':int(iso.sum()),'actualOriginalOwnerRawFaceTriangleIDSHA':ah(np.flatnonzero(iso)),'actualSourceNeutralLocalCamera':cam,'actualSourceDevVisibility':v,'actualNeutralIsolatedVisibilityQualified':bool(sum(x['knownNeutralIsolatedActualOwnerIncidentFacePixels']>=25 for x in v)>=2),'actualNeutralAssembledVisibilityQualified':bool(sum(x['knownNeutralAssembledIncidentFacePixels']>=25 for x in v)>=2)}
 targets[k]=t
 print(k,rows[k],t,flush=True)
res={'actualSourceFBXSHA':sha(a),'actualOriginalNeutralVT':{k:[len(v['P']),len(v['T'])]for k,v in g.items()},'actualOriginalSourceAttrs':attrs(g),'knownUnilateralSupportRows':rows,'actualInputFieldIdentityGroups':list(groups.values()),'targets':targets,'sourceNeutralAndKnownUnilateralOnly':True,'scope':'Source original patch actual known unilateral fields and bilateral sparse metadata only. No selected original bilateral native target dP extraction or current target shape renders. Earlier broad parser instantiated selected true target values in memory but source scout used only known original L/R fields; prior source exposure disclosed. Source geometry rendering neutral only.'};wr(D/'source-qualification.json',res);print(hf(D/'source-qualification.json'))
