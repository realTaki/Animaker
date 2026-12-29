"""Independent exact raw native all payload and lawful same native skin ownership check."""
from owner_source import *
from copy import deepcopy
def verify(g,p,c,rec,cfg):
 a=deepcopy(g.doc);b=deepcopy(c.doc);assert rec['actualCandidateSHA256']==S(c.path)
 ai=set();rows={};prot={}
 for n in NAMES:
    z=part(g,p,n);r,q=paired_rows(z,cfg['maximumRawRestPairDistanceM']);pair=np.array([(x['targetRow'],x['ownerId'])for x in r['pairs']],int);ids=np.array(r['exteriorRawIDs'],int);prot[n]=ids
    s={}
    for attr in ('JOINTS_0','WEIGHTS_0'):
        i=z['primitive']['attributes'][attr];ai.add(i);x=c.array(i);v=g.array(i)
        assert x.dtype==v.dtype and x.shape==v.shape and x[ids].tobytes()==v[ids].tobytes() and x[pair[:,0]].tobytes()==v[pair[:,1]].tobytes()
        for k,op in [('min',np.min),('max',np.max)]:
            if k in a['accessors'][i]:assert b['accessors'][i][k]==op(x,axis=0).tolist()
            a['accessors'][i].pop(k,None);b['accessors'][i].pop(k,None)
        s[attr]={'actualProtectedOuterRawSlotsExact':True,'actualTargetRawSlotsEqualOriginalOuterOwner':True,'actualRawSHA256':digest(x)}
    assert q['actualLegalTargetRowIDsSHA256']==rec['shells'][n]['actualLegalTargetIDsSHA256']
    # Exact source and B original topology, physical seam duplicate J/W rows.
    top,first,inv=exact_weld(z['raw']['POSITION'],z['F']);assert top['Euler']==2 and not any(top[k]for k in ('boundaryEdges','nonmanifoldEdges','unbalancedHalfEdges','indexDegenerateFaces'))
    for attr in ('JOINTS_0','WEIGHTS_0'):
        v=c.array(z['primitive']['attributes'][attr]);assert v.tobytes()==v[first][inv].tobytes()
    rows[n]={'actualOriginalPhysicalTopology':top,'actualAllExactDuplicateRawJAndWSlots':True,'actualLegalInnerRows':len(pair),'actualProtectedExteriorRows':len(ids),'actualNativeAttributesReadback':s}
 views={g.doc['accessors'][i]['bufferView']for i in ai}
 for i in range(len(g.doc['accessors'])):
    if i not in ai:assert g.rawsig(i)==c.rawsig(i)
 for i in range(len(g.doc['bufferViews'])):
    if i not in views:assert g.view(i)==c.view(i)
 assert a==b
 return {'actualNativeOriginalMetadataExactExceptChangedAccessorMinMax':True,'actualEveryOutsideSelectedJOINTS_WEIGHTSRawAccessorAndBufferExact':True,'actualOriginalNativeAllPIUVNRigAndAnimationExact':True,'shells':rows},prot
