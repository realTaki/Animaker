"""Native source identity/region/graph/clip metadata qualification only; no held or strict labels."""
from source import *
if __name__=='__main__':
    m,z=read_source();a=cfg();P=z['sourcePhysicalP'];F=z['F'];r=json.load(open(PATHS['originalSourceReceipt']))
    assert r['source_sha']=='73aa62ee0a8805cda3a1649ffffb4a4899412f4da60bd206787602c7c19af0b0'
    clipdesc={}
    for n in a['clips']:
        t=m.clip_length(n);assert t==2.0
        c=m.clip(n);rows=[]
        for ch in c['channels']:
            s=c['samplers'][ch['sampler']];time=m.array(s['input']).ravel();v=m.array(s['output']);assert np.all(np.diff(time)>0)and np.isfinite(v).all()and len(time)==len(v)
            rows.append({'nativeChannelNode':ch['target']['node'],'actualJointName':m.nodes[ch['target']['node']].get('name'),'actualTargetPath':ch['target']['path'],'actualNativeKeys':time.tolist(),'interpolation':s.get('interpolation','LINEAR')})
        assert all(x['actualTargetPath']=='rotation'for x in rows)
        clipdesc[n]={'actualDurationSeconds':t,'actualNativeChannels':rows}
    names=np.unique(z['F'][z['selected']]);assert np.array_equal(names,z['roi'])
    # Source metadata only, no evaluation of candidate lattice or withheld odd poses.
    e=np.asarray(sorted(z['twoHopExclusions']),'<i8');prior=json.load(open(PATHS['priorContactReceipt']))
    result={'scope':'Untouched authorized CC0 native Siroino original source and exact lineage, actual neutral rest only and original authored diagnostic clip keys metadata. No pose proxy computed, no strict contacts evaluated or held subframe labels read. Native source export previously inherited repair of three author source invalid skin weight rows per earlier source provenance, not new edits.','creatorReference':'https://booth.pm/ja/items/8268676','licenseScope':'Actual CC0 SiroinoSotai PC body source; prior verified source provenance; unrelated separately licensed dependencies excluded. No source binary or private source coordinates in handoff.','sourceSHA256':{k:S(v)for k,v in PATHS.items()},'originalFBXSHA256':r['source_sha'],'actualNativeRawVertices':len(z['rawRestP']),'actualNativePhysicalOriginalVertices':len(P),'actualOriginalNativeTriangles':len(F),'actualOriginalLineageExactPhysicalSourceFaceIDs':True,'actualRestDuplicatePositionAndTrueOriginalPhysicalIDExact':True,'actualOriginalSourceNativeRegionFaces':int(z['selected'].sum()),'actualOriginalSourceRegionPhysicalVertices':len(names),'actualRegionOriginalFaceIDsSHA256':digest(np.flatnonzero(z['selected']).astype('<i8')),'actualRegionOriginalVertexIDsSHA256':digest(names.astype('<i8')),'actualSourceOriginalFIDsSHA256':digest(F.astype('<i8')),'actualSourceGraphTwoHopExcludedPhysicalPairCount':len(e),'actualSourceGraphTwoHopExcludedPhysicalPairSHA256':digest(e),'actualNativeSourceClipMetadata':clipdesc,'historicalOriginalWholeBodyContactCountsContextOnly':{n:prior['states'][n]['PC-original-copy']['strict_pairs']for n in ['rest','Finger_L_curl','Combined_L']},'historicalContactCountsNotThisStudyRegionOrLabels':True}
    (D/'qualification.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');print(result)
