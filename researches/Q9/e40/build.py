"""One source-only fixed-grid diagonal choice; no held engine call."""
from source import *
import time
import struct
def pick_diagonals(z,dev):
    options=[]
    for which in (0,1):
        f=fronts(np.full(Q,which,bool));F=np.vstack((f,f[:,[0,2,1]]+K,z['F'][2*T:]))
        states=[cell_measures(P,F)for P in dev]
        ok=np.logical_and.reduce([np.isfinite(x['q']).all(axis=(0,2))&(x['area2']>1e-12).all(axis=(0,2))&(x['signed']>0).all(axis=(0,2))for x in states])
        score=np.maximum.reduce([np.maximum.reduce([x['turn'].max(axis=0)/30.,.25/np.maximum(x['q'].min(axis=(0,2)),1e-30),.5/np.maximum(x['cos'].min(axis=(0,2)),1e-30)])for x in states])
        score=np.where(ok,score,np.inf);options.append((ok,score))
    o,a=options[0];p,b=options[1];choice=p&(~o|(b<a));abstain=~o&~p
    return choice,abstain,{'actualOriginalAdmissibleCells':int(o.sum()),'actualAlternateAdmissibleCells':int(p.sum()),'actualBothAdmissibleCells':int((o&p).sum()),'actualNeitherAdmissibleCells':int(abstain.sum()),'actualSelectedAlternateCells':int(choice.sum())}
def direct_native_write(g,z,choices,path):
    # Same-size direct binary payload, original complete JSON and all other data
    # exact. No re-exporter/normal recalculation or vertex duplication.
    b=bytearray(g.path.read_bytes());json_len=struct.unpack_from('<I',b,12)[0];binstart=28+json_len
    for n,x in z.items():
        i=x['primitive']['indices'];a=g.doc['accessors'][i];w=g.doc['bufferViews'][a['bufferView']]
        assert sum(i==r[k]for r,k in refs(g.doc))==1 and sum(v['bufferView']==a['bufferView']for v in g.doc['accessors'])==1
        assert not any(w.get('bufferView')==a['bufferView']for w in g.doc.get('images',[]))
        f=fronts(choices[n]);F=np.vstack((f,f[:,[0,2,1]]+K,x['F'][2*T:]));raw=F.reshape(-1,1).astype(g.array(i).dtype).tobytes()
        assert len(raw)==w['byteLength']==g.array(i).nbytes and a.get('byteOffset',0)==0 and w.get('byteStride',g.array(i).dtype.itemsize)==g.array(i).dtype.itemsize
        start=binstart+w.get('byteOffset',0);b[start:start+len(raw)]=raw
    path.write_bytes(b)
if __name__=='__main__':
 from glb import refs
 for l in (D/'prereg.sha256').read_text().splitlines():
    h,p=l.split(maxsplit=1);assert S(D/p)==h
 cfg=json.load(open(D/'config.json'));q=json.load(open(D/'qualification.json'));assert q['actualSourceSHA256']==SH;g,p=get_source();z={n:part(g,p,n)for n in NAMES}
 ds={n:[]for n in NAMES}
 for c,m in states(p,cfg['developmentStates']):
    for n in NAMES:assert np.array_equal(z[n]['F'],m[n].triangles);ds[n].append(m[n].points)
 O=D/'candidates';O.mkdir(exist_ok=False);receipt={}
 for arm in ('A','B'):
    start=time.monotonic();choices={};rr={}
    for n in NAMES:
        wh,abstain,stats=pick_diagonals(z[n],ds[n][:1]if arm=='A'else ds[n]);choices[n]=wh
        rr[n]={**stats,'selectedAlternateCellIDs':np.flatnonzero(wh).tolist(),'retainedInheritedBothInadmissibleCellIDs':np.flatnonzero(abstain).tolist()}
    path=O/f'{arm}.glb';direct_native_write(g,z,choices,path)
    receipt[arm]={'actualCandidateSHA256':S(path),'actualFileBytes':path.stat().st_size,'shells':rr,'actualBuildSeconds':time.monotonic()-start}
    print(arm,receipt[arm]['actualCandidateSHA256'],[(n,v['actualSelectedAlternateCells'],v['actualNeitherAdmissibleCells'])for n,v in rr.items()],flush=True)
 (D/'candidate-receipt.json').write_text(json.dumps({'actualSourceSHA256':SH,'actualPreregSHA256':S(D/'prereg.sha256'),'actualQualificationSHA256':S(D/'qualification.json'),'arms':receipt},indent=2)+'\n')
