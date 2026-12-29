from source import *
import time
if __name__=='__main__':
 for n in ('qualification-lock.sha256','source-dependencies.sha256'):
  for l in (D/n).read_text().splitlines():
   h,p=l.split(maxsplit=1);assert S(D/p)==h
 start=time.perf_counter();C=cfg();O=D/'private-components';O.mkdir(exist_ok=False);V=D/'private-development';V.mkdir(exist_ok=False);allout={};pos=set();neg=set();eligiblePairs=set()
 for role,(p,h)in SRC.items():
  assert S(p)==h;g=PosedGLB(p);roster=[x for x in C['pairRoster']if x['role']==role];req=defaultdict(set)
  for r in roster:
   for k in ('outer','inner'):name,cid=r[k];req[name].add(cid)
  z=components(role,g,req);meta={}
  for c in C['development'][role]+C['held'][role]:
   if c['clip']:assert 0<c['time']<g.clip_length(c['clip'])
   meta[c['id']]={'clip':c['clip'],'time':c['time'],'duration':g.clip_length(c['clip'])if c['clip']else None,'heldMetadataOnly':c in C['held'][role]}
  comp={};keys={}
  for i,(key,x)in enumerate(sorted(z.items())):
   k=f'{role}-comp-{i:02}';keys[key]=k;f=O/f'{k}.npz';np.savez_compressed(f,**{a:v for a,v in x.items()if isinstance(v,np.ndarray)});comp[k]={'part':key[0],'edgeComponentIndex':key[1],'sourceNodeID':x['node'],'actualSourceOriginalClosedTopology':x['topology'],'qualifiedTopology':x['qualifiedTopology'],'actualSourceOriginalFaceIDsSHA256':digest(x['sourceFaceIDs'].astype('<i8')),'actualSourceOriginalPhysicalIDsSHA256':digest(x['originalPhysicalIDs'].astype('<i8')),'actualPrivateSourceComponentSHA256':S(f)}
  rows=[];pairmeta={}
  neutral=C['development'][role][0];nt=state(g,neutral,z)
  for r in roster:
   a=tuple(r['outer']);i=tuple(r['inner']);A=nt[a]['P'];B0=nt[i]['P'];bbox=float(min(np.r_[B0.min(0)-A.min(0),A.max(0)-B0.max(0)]));v=sample(B0,z[i]['originalPhysicalIDs'],C['sampleCount']);innerid=v.tolist()if v is not None else []
   ok=bbox>C['sourceQual']['sourceRestStrictNestingAABBGapM']and abs(nt[a]['actualPosedSignedVolumeM3'])>abs(nt[i]['actualPosedSignedVolumeM3'])and v is not None
   pairmeta[r['id']]={'actualOuterComponentKey':keys[a],'actualInnerComponentKey':keys[i],'actualFixedRestNestedAABBGapM':bbox,'actualInnerOriginalPhysicalSourceSampleIDs':z[i]['originalPhysicalIDs'][v].tolist()if v is not None else [],'actualInnerLocalSampleIndices':innerid,'qualifiedFixedRestNestedAndSampleRoster':bool(ok)}
  for c in C['development'][role]:
   t=time.perf_counter();p0=nt if c==neutral else state(g,c,z);compmeta={};wp={}
   for key,v0 in p0.items():
    k=keys[key];P=v0['P'];wp[k]=P;compmeta[k]={k0:v for k0,v in v0.items()if k0!='P'};compmeta[k]['actualSourceWorldSHA256']=digest(P)
   f=V/f'{c["id"]}-worlds.npz';np.savez_compressed(f,**wp);scope=[]
   for r in roster:
    a=tuple(r['outer']);i=tuple(r['inner']);p1=p0[a];p2=p0[i];rr=pairmeta[r['id']];ok=rr['qualifiedFixedRestNestedAndSampleRoster']and p1['eligibleSourceClosedPose']and p2['eligibleSourceClosedPose'];z0={'pairID':r['id'],'actualSourcePairEligible':ok}
    if not ok:
     z0['reason']='fixed source nesting/sample roster, source closed topology or native duplicate/self/area/volume support unavailable';scope.append(z0);continue
    eligiblePairs.add(r['id']);P=p1['P'];Q=p2['P'];fs=cross(z[a],z[i],P,Q)
    assert np.all((fs[:,0]>=0)&(fs[:,0]<len(z[a]['F']))) and np.all((fs[:,1]>=0)&(fs[:,1]<len(z[i]['F'])))
    pp=np.column_stack((z[a]['sourceFaceIDs'][fs[:,0]],z[i]['sourceFaceIDs'][fs[:,1]]));pfile=V/f'{c["id"]}-{r["id"]}-crossings.npy';np.save(pfile,pp)
    idx=np.asarray(rr['actualInnerLocalSampleIndices'],int);points=Q[idx];truth=reference(points,P,z[a]['F']);ct=Counter(x['label']for x in truth)
    z0.update({'actualSourceStrictCrossCount':len(pp),'actualSourceOriginalFacePairIDsSHA256':digest(pp.astype('<i8')),'actualPrivateOriginalCrossingPairArraySHA256':S(pfile),'actualSourceOriginalSurfacePointIDs':rr['actualInnerOriginalPhysicalSourceSampleIDs'],'actualSourceQueryPointsSHA256':digest(points),'actualIndependentReferenceSamples':truth,'actualConfidentInside':ct['inside'],'actualConfidentOutside':ct['outside'],'actualUnknown':ct['unknown']})
    if len(pp)==0:
     if ct['inside']>=C['sourceQual']['minConfidentSamplesForQualification']:pos.add(r['id'])
     if ct['outside']>=C['sourceQual']['minConfidentSamplesForQualification']:neg.add(r['id'])
    scope.append(z0)
    print(c['id'],r['id'],'strict',len(pp),'inside/outside/unknown',ct['inside'],ct['outside'],ct['unknown'],flush=True)
   rows.append({'actualState':c,'actualPrivateComponentWorldsSHA256':S(f),'actualSelectedSourceComponents':compmeta,'actualPairRows':scope,'actualSourceStateWallSeconds':time.perf_counter()-t})
  allout[role]={'actualSourceSHA256':h,'actualSourceOriginalComponents':comp,'actualFixedPairMetadata':pairmeta,'actualDevelopmentRows':rows,'actualHeldMetadataOnly':meta}
 a=C['sourceQual'];gates={'actualAllExpectedOriginalFixedPairComponentIDsFound':sum(len(x['actualFixedPairMetadata'])for x in allout.values())==len(C['pairRoster']),'actualDistinctStrictZeroPositivePairSupportEnough':len(pos)>=a['minDistinctStrictZeroPositivePairs'],'actualDistinctStrictZeroNegativePairSupportEnough':len(neg)>=a['minDistinctStrictZeroNegativePairs'],'actualDistinctUnionSupportEnough':len(pos|neg)>=a['minUnionDistinctStrictZeroPairs']}
 out={'scope':'Source-only genuine native named clothing/hair/ear/coat closed component qualification; actual original selected source proper cross pairs separate from full independent winding at 32 original inner surface vertices; near-surface unknown. No candidate ray parity, no held posed source scene, no source file/model modification, neither full containment assertion nor art/intent.','actualSourceRoles':allout,'actualDistinctAnyEligibleDevelopmentPairIDs':sorted(eligiblePairs),'actualStrictZeroPositiveReferenceSamplePairIDs':sorted(pos),'actualStrictZeroNegativeReferenceSamplePairIDs':sorted(neg),'actualDistinctSupportUnion':len(pos|neg),'actualSourceQualificationGates':gates,'qualified':all(gates.values()),'actualNewHeldSourcePosesAccessed':0,'actualSourceQualificationWallSeconds':time.perf_counter()-start}
 dump(D/'qualification.json',out);print('source qualification',gates,'pos',sorted(pos),'neg',sorted(neg),'actual seconds',out['actualSourceQualificationWallSeconds'],S(D/'qualification.json'),flush=True)
