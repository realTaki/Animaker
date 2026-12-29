from source import *
from datetime import datetime,timezone
def lock(n):
 for l in (D/n).read_text().splitlines():
  h,p=l.split(maxsplit=1);assert S(D/p)==h
if __name__=='__main__':
 lock('qualification-lock.sha256');lock('untextured-scope-lock.sha256')
 old=J(D/'qualification.json');assert not old['qualified'] and S(D/'qualification.json')=='ccb74665debe8ba5e886cc4337a9b312f1bf888ff09c41a95d096555478bfd7a'
 assert S(D/'private-source-geometry.npz')==old['actualPrivateSourceGeometrySHA256'] and old['actualNativeHeldPosedScenesAccessed']==0 and S(SRC)==EXPECT
 m=PosedGLB(SRC);d=m.doc;p=d['meshes'][d['nodes'][cfg()['sourceNodeID']]['mesh']]['primitives'][0];mat=d['materials'][p['material']];assert p['material']==123 and 'COLOR_0'in p['attributes']and not d.get('textures')and not d.get('images')and not any('Texture'in x or x=='extensions'for x in mat)and not any('Texture'in x for x in mat['pbrMetallicRoughness'])
 z=np.load(D/'private-source-geometry.npz');P=z['P'];F=z['F'];L=z['lock'];W=z['W'];UV=z['UV'];DM=z['trainMorphP'];C=cfg();g=C['guards'];qq=C['sourceQualification']
 T,E,c0=topo(P,F);assert T==old['actualOriginalTopology']
 free=(~L[E].any(1))&(c0==2);dist=np.linalg.norm(P[E[:,0]]-P[E[:,1]],axis=1)*1000;wd=np.abs(W[E[:,0]]-W[E[:,1]]).sum(1);uv=np.linalg.norm(UV[E[:,0]]-UV[E[:,1]],axis=1);dm=np.linalg.norm(DM[:,E[:,0]]-DM[:,E[:,1]],axis=2).max(0)*1000
 common=free&(dist<=g['maxRestEndpointDistanceMm'])&(wd<=g['maxWeightL1'])&(dm<=g['maxTrainingMorphDeltaDifferenceMm'])
 oldlegal=common&(uv<=g['maxUVEndpointDistance']);assert int(oldlegal.sum())==old['actualOriginalEligibleEdgesInitial']==0
 gates=dict(old['qualificationGates']);k='G4 optimistic original eligible edge domain enough';assert sum(gates.values())==4 and not gates[k];gates[k]=bool(common.sum()>=qq['minInitialLegalEdgeNecessaryMultiplier']*old['actualRequiredCollapseCount'])
 pairs=[]
 for row in old['actualOriginalDevShapeDataRows']:
  lab=row['actualState']['id'];f=D/'private-development'/f'{lab}-proper.json';w=D/'private-development'/f'{lab}.npy'
  assert S(w)==row['actualPrivateWorldSHA256'] and digest(np.load(w))==row['actualNativeOriginalWorldSHA256'] and S(f)==row['actualPrivateOriginalContactIDsSHA256']
  q=J(f);assert {k:len(v)for k,v in q.items()}==row['originalProperByOwner'];a={(k,tuple(x))for k,v in q.items()for x in v};pairs.append(a)
 out={'scope':'One approved source-only untextured applicability clarification; no new source pose/render/contact candidate or held. Original failed UV guard retained and actual raw UV source bytes remain at survivors, no future atlas mapping claim.','actualFirstQualificationSHA256':S(D/'qualification.json'),'actualSourceScopeClarificationLockSHA256':S(D/'untextured-scope-lock.sha256'),'actualSourceOriginalHeadMaterial':mat,'actualSelectedOriginalHeadMaterialID':p['material'],'actualOriginalTextureCount':len(d.get('textures',[])),'actualOriginalImageCount':len(d.get('images',[])),'actualOriginalFreeEdges':int(free.sum()),'actualOriginalFreeUVEdgeDistanceMinMedianAndMax':list(map(float,np.quantile(uv[free],[0,.5,1]))),'actualOriginalFreeOtherEligibilityCounts':{k:int(np.sum(free&x))for k,x in [('distance',dist<=g['maxRestEndpointDistanceMm']),('weights',wd<=g['maxWeightL1']),('trainMorphDelta',dm<=g['maxTrainingMorphDeltaDifferenceMm'])]},'actualFormerEligibleEdgeCount':int(oldlegal.sum()),'actualQualifiedUntexturedEligibleEdgeCount':int(common.sum()),'actualRequiredCollapseCount':old['actualRequiredCollapseCount'],'actualSameThreeStoredSourcePrivateWorldAndProperIDHashesVerified':True,'actualDevOriginalProperPairSetCounts':[{'id':r['actualState']['id'],'count':len(p),'newVsDefault':len(p-pairs[0]),'lostVsDefault':len(pairs[0]-p)}for r,p in zip(old['actualOriginalDevShapeDataRows'],pairs)],'actualRequalifiedGates':gates,'qualified':all(gates.values()),'actualHeldPosedScenesAccessed':0,'actualNewSourcePosedScenesAccessed':0,'actualRequalificationUTC':datetime.now(timezone.utc).isoformat()}
 dump(D/'qualification-untextured.json',out);print(out)
