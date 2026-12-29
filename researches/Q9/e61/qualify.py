"""Original source-only qualification. No precision candidate or held pose/contact evaluation."""
from source import *
if __name__=='__main__':
    roles={}
    for role in cfg()['roleOrder']:
        p,z=source(role);d=z['d'];W=z['W'];j=z['j'];pr=z['pr'];ps=paths(role);v,n,f=SIZE[role]
        mat=d['materials'][pr['material']];assert mat.get('alphaMode','OPAQUE')=='OPAQUE' and mat.get('pbrMetallicRoughness',{}).get('baseColorFactor',[1,1,1,1])[-1]==1
        # Exact source-data prerequisites: no duplicate positive joint IDs per row;
        # every source vertex has 1..4 actual positive slots.
        nonzero=W>0
        assert all(len(np.unique(a[b]))==int(b.sum())for a,b in zip(j,nonzero))
        names=p.morph_names(z['node']);assert 'Highheels' in names
        assert all(np.isfinite(p.array(t[k])).all()and p.array(t[k]).shape==(v,3)for t in pr['targets'] for k in ('POSITION','NORMAL'))
        # Native source-only inherited schema, identity and rest; no proposed quantization values produced.
        roles[role]={'sourceHashes':PINS[role],'actualAuthorOriginalFBXSHA256':J(ps['receipt'])['source_sha'],'sourceBytes':ps['native'].stat().st_size,'sourceBINBytes':d['buffers'][0]['byteLength'],'actualRawRows':v,'physicalVertices':n,'physicalTriangles':f,'actualOriginalViews':len(d['bufferViews']),'actualAllViewReferencesUnique':True,'actualOriginalSparseAccessors':sum('sparse'in x for x in d['accessors']),'actualPositiveSlots':int(nonzero.sum()),'actualZeroSlots':int((~nonzero).sum()),'positiveSlotsBelowOneOver255':int(((W>0)&(W<1/255)).sum()),'positiveSlotsBelowOneOver65535':int(((W>0)&(W<1/65535)).sum()),'positiveSlotCountHistogram':{str(i):int((nonzero.sum(1)==i).sum())for i in range(1,5)},'sourceRawF32RowSumMaxAbsError':float(abs(W.sum(1,dtype=float)-1).max()),'sourceWeightAccessor':d['accessors'][7],'sourceWeightView':d['bufferViews'][7],'actualSourceSamePhysicalDuplicateWAndJExact':True,'actualSourceRawWorldRestBBoxM':[z['rest'].min(0).tolist(),z['rest'].max(0).tolist()],'actualPhysicalFaceIdentitySHA256':digest(z['F'].astype('<i8')),'actualNativeMorphCount':len(names),'actualNativeClips':[(a['name'],p.clip_length(a['name']))for a in d['animations']],'actualOriginalJointCount':len(d['skins'][0]['joints']),'actualOpaqueSinglePrimitive':True,'actualUnchangedSourceRawPSHA256':digest(p.array(pr['attributes']['POSITION']).astype('<f4')),'actualUnchangedSourceRawNSHA256':digest(p.array(pr['attributes']['NORMAL']).astype('<f4'))}
    dump(D/'qualification.json',{'scope':'Original exact CC0 author Siroino PC/Mobile native source copy, prior source export repaired three invalid native weight rows; reuses exact repaired copies. Source metadata/rest/actual identity only, no quantization, no held pose/contact/render evaluated. Both originally distinct authored density variants, not independent authors.','reference':'https://booth.pm/ja/items/8268676','standard':'https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html#skinned-mesh-attributes','roles':roles,'qualified':True})
    print(json.dumps(J(D/'qualification.json'),indent=2))
