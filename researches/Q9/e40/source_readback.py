"""Independent standard glTF native index-only readback with original matching cell/skin evidence."""
from source import *
from copy import deepcopy
def verify(g,p,path,receipt):
 c=GLB(path);assert S(path)==receipt['actualCandidateSHA256'];a=deepcopy(g.doc);b=deepcopy(c.doc)
 chosen=set();rows={}
 for n in NAMES:
    z=part(g,p,n);r=receipt['shells'][n];pr=z['primitive'];index=pr['indices'];chosen.add(index)
    i=np.array(r['selectedAlternateCellIDs'],int);w=np.zeros(Q,bool);w[i]=True;assert len(i)==len(np.unique(i))and i.min(initial=0)>=0 and i.max(initial=0)<Q
    f=fronts(w);expected=np.vstack((f,f[:,[0,2,1]]+K,z['F'][2*T:]))
    F=c.array(index).astype(int).reshape(-1,3);assert np.array_equal(F,expected)
    topo,_,_=exact_weld(z['raw']['POSITION'],F);assert topo['Euler']==2 and not any(topo[k]for k in ('boundaryEdges','nonmanifoldEdges','unbalancedHalfEdges','indexDegenerateFaces'))
    # Existing native index accessor range must stay valid and equal (all source vertices still used).
    assert c.array(index).dtype==g.array(index).dtype and c.array(index).shape==g.array(index).shape and c.array(index).min()==g.array(index).min()and c.array(index).max()==g.array(index).max()
    rows[n]={'actualExactOriginalNativeRimIndices':True,'actualOriginalPairedNativeCellRosterAndOppositeWinding':True,'actualNativePhysicalClosure':topo,'actualChangedPhysicalCellCount':int(w.sum()),'actualNativeIndexSHA256':digest(F.astype('<i8'))}
 views={g.doc['accessors'][i]['bufferView']for i in chosen}
 for i in range(len(g.doc['accessors'])):
    if i not in chosen:assert g.rawsig(i)==c.rawsig(i)
 for i in range(len(g.doc['bufferViews'])):
    assert g.doc['bufferViews'][i]==c.doc['bufferViews'][i]
    if i not in views:assert g.view(i)==c.view(i)
 # I-only payload and identical native JSON in all respects.
 assert a==b and len(g.buf)==len(c.buf)
 return {'actualAllOtherNativeArrayAndMetadataExact':True,'actualAllNativePositionNormalUVSkinAnimationMaterialsExact':True,'actualOriginalStandardNativeJSONExact':True,'actualShells':rows}
