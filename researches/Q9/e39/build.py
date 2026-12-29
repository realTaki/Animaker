"""One prospective fixed-budget native key selection. Original source unchanged."""
from pathlib import Path
import json,time,hashlib,copy
import numpy as np
from glb import GLB,S,SOURCE,refs,write
from key_budget import uniform_indices,greedy_indices
from inspect_source import select
D=Path(__file__).parent
def digest(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def build(g,role,rc,qual,arm,target):
    t0=time.monotonic();ai,eligible,grid,_,_,_=select(g,role,rc);assert ai==qual['clipIndex']and eligible==qual['eligibleSamplerIndices']
    d=copy.deepcopy(g.doc);clip=d['animations'][ai];k=(len(grid)+1)//2;changed={};rows=[]
    for si in eligible:
        sam=clip['samplers'][si];ch=next(x for x in clip['channels']if x['sampler']==si);path=ch['target']['path']
        it,iv=sam['input'],sam['output'];t=g.array(it);v=g.array(iv);n=len(t);assert n==len(v)==len(grid)
        ix=uniform_indices(n,k)if arm=='A'else greedy_indices(t[:,0],v,k,path=='rotation')
        assert len(ix)==k and ix[0]==0 and ix[-1]==n-1
        for acc,x in [(it,t[ix]),(iv,v[ix])]:
            m=d['accessors'][acc];vi=m['bufferView'];view=d['bufferViews'][vi]
            assert sum(z[k1]==acc for z,k1 in refs(d))==1
            assert sum(z['bufferView']==vi for z in d['accessors'])==1
            assert not any(z['bufferView']==vi for z in d.get('images',[]))
            assert view.get('byteStride',x.shape[1]*4)==x.shape[1]*4 and m.get('byteOffset',0)==0 and vi not in changed
            assert view['byteLength']==g.array(acc).nbytes
            changed[vi]=x.tobytes();m['count']=len(x)
            for key,op in [('min',np.min),('max',np.max)]:
                if key in m:m[key]=op(x,axis=0).tolist()
            view['byteLength']=len(changed[vi])
        rows.append({'sampler':si,'targetNode':ch['target']['node'],'path':path,'originalKeyCount':n,'retainedKeyCount':k,'retainedOriginalNativeKeyIndices':ix.tolist(),'retainedRawTimeSHA256':digest(t[ix]),'retainedRawValueSHA256':digest(v[ix])})
    buf=bytearray()
    for vi,w in enumerate(d['bufferViews']):
        buf.extend(b'\0'*((-len(buf))%4));w['byteOffset']=len(buf)
        b=changed.get(vi,g.view(vi));assert len(b)==w['byteLength'];buf.extend(b)
    write(target,d,bytes(buf));h=GLB(target)
    return {'actualSourceSHA256':S(g.path),'actualCandidateSHA256':S(target),'actualSourceFileBytes':g.path.stat().st_size,'actualCandidateFileBytes':target.stat().st_size,'actualOriginalSelectedKeyPayloadBytes':sum(len(g.view(i))for i in changed),'actualRetainedSelectedKeyPayloadBytes':sum(map(len,changed.values())),'actualChangedBufferViews':sorted(changed),'actualKeySelectionRows':rows,'actualBuildSeconds':time.monotonic()-t0}
if __name__=='__main__':
    for l in (D/'prereg.sha256').read_text().splitlines():
        h,p=l.split(maxsplit=1);assert S(D/p)==h
    q=json.load(open(D/'qualification.json'));cfg=json.load(open(D/'config.json'));O=D/'candidates';O.mkdir(exist_ok=False)
    result={}
    for role,s in SOURCE.items():
        assert S(s['path'])==s['sha256'];g=GLB(s['path']);result[role]={}
        for arm in ('A','B'):
            r=build(g,role,cfg['roles'][role],q['roles'][role],arm,O/f'{role}-{arm}.glb');result[role][arm]=r
            print(role,arm,'candidate',r['actualCandidateSHA256'],'file bytes',r['actualSourceFileBytes'],r['actualCandidateFileBytes'],'selected payload',r['actualOriginalSelectedKeyPayloadBytes'],r['actualRetainedSelectedKeyPayloadBytes'],'seconds',r['actualBuildSeconds'],flush=True)
    (D/'candidate-receipt.json').write_text(json.dumps({'actualPreregSHA256':S(D/'prereg.sha256'),'actualQualificationSHA256':S(D/'qualification.json'),'roles':result},indent=2)+'\n')
