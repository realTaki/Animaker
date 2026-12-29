"""Prospectively locked known-layout glTF normalized weight compaction; source P/I/rig untouched."""
from source import *
import copy,time

def simplex(W,maximum):
    # Normalize original binary32 promoted to binary64; preserve exact support.
    # Initial lower bound >=1 on every positive slot. Add or remove one integer
    # with smallest convex squared-error marginal until row sum is exact.
    # Stable tie rule first (lowest native slot). No fitting or joint reorder.
    w=W.astype(float);w/=w.sum(1,keepdims=True);q=w*maximum
    lo=(w>0).astype(np.int64);a=np.maximum(np.floor(q).astype(np.int64),lo)
    remain=maximum-a.sum(1)
    for direction in (1,-1):
        while True:
            r=np.flatnonzero(remain*direction>0)
            if not len(r):break
            av=a[r];z=q[r]
            valid=(lo[r]>0) if direction>0 else (av>lo[r])
            delta=2*direction*(av-z)+1
            delta[~valid]=np.inf
            k=delta.argmin(1);assert np.isfinite(delta[np.arange(len(r)),k]).all()
            a[r,k]+=direction;remain[r]-=direction
    assert np.all(a.sum(1)==maximum) and np.array_equal(a>0,w>0)
    # Independent exchange optimality for separable convex integer objective:
    # no feasible one-unit transfer can reduce row squared error.
    inc=2*(a-q)+1;dec=-2*(a-q)+1
    for i in range(4):
        for j in range(4):
            if i==j:continue
            good=(a[:,i]>lo[:,i])&(lo[:,j]>0)
            assert np.all((dec[:,i]+inc[:,j])[good]>=-1e-9)
    return a.astype('u1' if maximum==255 else '<u2')

def pack(d,blobs,weight,ctype,out):
    nb=bytearray();nd=copy.deepcopy(d);nd['accessors'][7]['componentType']=ctype;nd['accessors'][7]['normalized']=True
    for i,v in sorted(enumerate(d['bufferViews']),key=lambda t:t[1]['byteOffset']):
        while len(nb)%4:nb.append(0)
        data=weight.tobytes() if i==7 else blobs[i]
        nd['bufferViews'][i]['byteOffset']=len(nb);nd['bufferViews'][i]['byteLength']=len(data);nb.extend(data)
    while len(nb)%4:nb.append(0)
    nd['buffers'][0]['byteLength']=len(nb)
    text=json.dumps(nd,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()
    text+=b' ' * (-len(text)%4)
    with out.open('xb')as f:
        f.write(struct.pack('<4sII',b'glTF',2,28+len(text)+len(nb)));f.write(struct.pack('<II',len(text),0x4e4f534a));f.write(text);f.write(struct.pack('<II',len(nb),0x004e4942));f.write(nb)

def verify(role,source_path,out,ctype):
    d,b=unpack(source_path);W,old,prim=inspect_layout(d,b)
    nd,nb=unpack(out);Q,new,newprim=inspect_layout(nd,nb,ctype)
    assert set(old)==set(new) and all(old[i]==new[i]for i in old if i!=7)
    assert np.array_equal(Q>0,W>0)
    maximum=int(np.iinfo(Q.dtype).max);assert np.all(Q.sum(1,dtype=np.int64)==maximum)
    # Exact all semantic descriptors except chosen precision and repacking offsets/length.
    check=copy.deepcopy(nd);check['accessors'][7]=d['accessors'][7];check['buffers']=d['buffers']
    for i,v in enumerate(check['bufferViews']):
        v['byteOffset']=d['bufferViews'][i]['byteOffset'];v['byteLength']=d['bufferViews'][i]['byteLength']
    assert check==d and prim==newprim
    assert all(nd['bufferViews'][i]['byteLength']==d['bufferViews'][i]['byteLength']for i in old if i!=7)
    # Read back all source and candidate semantic arrays with separate posed glTF decoder,
    # including sparse morphs, source custom ID and inverse bind/animation streams.
    op=PosedGLB(source_path);np1=PosedGLB(out)
    assert all(np.array_equal(op.array(i),np1.array(i))for i in range(len(d['accessors']))if i!=7)
    assert np.array_equal(np1.array(7),Q.astype(float)/maximum)
    p,z=source(role);assert np.array_equal(Q,Q[z['first']][z['inv']])
    w=W.astype(float);w/=w.sum(1,keepdims=True);e=abs(Q.astype(float)/maximum-w)
    return {'sourceSHA256':S(source_path),'candidateSHA256':S(out),'candidateBytes':out.stat().st_size,'sourceBytes':source_path.stat().st_size,'actualWholeSavedBytes':source_path.stat().st_size-out.stat().st_size,'actualWeightSavedBytes':W.nbytes-Q.nbytes,'actualWeightBytes':Q.nbytes,'actualOriginalWeightBytes':W.nbytes,'integerMax':maximum,'rawType':str(Q.dtype),'actualPositiveSlotsExact':True,'actualIntegerRowsSumExact':True,'actualAllNonWeightRawViewsByteExact':True,'actualAllNonWeightDecodedAccessorExact':True,'actualAllOtherMetadataExactApartFromRepackOffsets':True,'actualRawOriginalSourcePhysicalDuplicateRowsExact':True,'actualWeightSlotAbsErrorP50P95Max':[float(x)for x in [np.percentile(e,50),np.percentile(e,95),e.max()]],'actualRowL1ErrorMeanMax':[float(e.sum(1).mean()),float(e.sum(1).max())],'actualWeightIntegerSHA256':digest(Q)}
def check_lock(name):
    for row in (D/name).read_text().splitlines():
        h,p=row.split(maxsplit=1);assert S(D/p)==h,p
if __name__=='__main__':
    check_lock('prereg.sha256')
    out=D/'candidates';out.mkdir(exist_ok=False);t=time.perf_counter();r={}
    for role in cfg()['roleOrder']:
        ps=paths(role);source(role);d,b=unpack(ps['native']);W,blobs,_=inspect_layout(d,b);r[role]={}
        for arm,m,ct in [('U8',255,5121),('U16',65535,5123)]:
            start=time.perf_counter();Q=simplex(W,m);f=out/f'{role}-{arm}.glb';pack(d,blobs,Q,ct,f)
            v=verify(role,ps['native'],f,ct);v['actualQuantizePackIndependentVerifyWallSeconds']=time.perf_counter()-start;r[role][arm]=v
            print(role,arm,v['actualWeightSavedBytes'],v['actualWholeSavedBytes'],v['actualWeightSlotAbsErrorP50P95Max'],flush=True)
    dump(D/'candidate-receipt.json',{'scope':'Only standard normalized integer WEIGHTS_0 chosen. All other source sparse and ordinary payloads exact; original source unchanged. Support retained exactly, integer row sums exact, independent marginal exchange-optimal quantization and decoded native accessor invariance. No pose evaluation.', 'actualPreregSHA256':S(D/'prereg.sha256'),'roles':r,'wallSeconds':time.perf_counter()-t})
