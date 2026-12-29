"""Native append-free same-length JOINTS/WEIGHTS data replacement, exact source other buffers."""
from owner_source import *
from glb import refs,write
from copy import deepcopy
import subprocess,time
if __name__=='__main__':
 for l in (D/'prereg.sha256').read_text().splitlines():
    h,p=l.split(maxsplit=1);assert S(D/p)==h
 q=json.load(open(D/'qualification.json'));assert q['nativeSource']['actualSourceSHA256']==SH and q['nativeSource']['actualPrivateSourceOwnerInputSHA256']==S(D/'private-owner-input.json');t0=time.monotonic();subprocess.run(['node','assign-owner.mjs'],cwd=D,check=True)
 g,p=get_source();z={n:part(g,p,n)for n in NAMES};priv=json.load(open(D/'private-owner-input.json'));ar=json.load(open(D/'assignment-receipt.json'));assert ar['actualPrivateSourceInputSHA256']==S(D/'private-owner-input.json')
 b=bytearray(g.buf[:g.doc['buffers'][0]['byteLength']]);d=deepcopy(g.doc);rr={}
 for n,m in z.items():
    prefix='left'if n.endswith('l/0')else'right';r=ar['shells'][n];src=priv['shells'][n];roster,jq=paired_rows(m,priv['maximumRawRestDistanceM']);assert src==roster
    pair=np.array([(x['targetRow'],x['ownerId'])for x in src['pairs']],int);protected=np.array(src['exteriorRawIDs'],int)
    changed={}
    for attr,typ,label in [('JOINTS_0','<u2','J'),('WEIGHTS_0','<f4','W')]:
       f=D/'private-native-assignment'/f'{prefix}-{label}.bin';raw=f.read_bytes();ai=m['primitive']['attributes'][attr];a=d['accessors'][ai];vi=a['bufferView'];w=d['bufferViews'][vi];x=np.frombuffer(raw,dtype=typ).reshape(-1,4);s=m['raw'][attr]
       assert x.shape==s.shape and x.dtype==s.dtype and len(raw)==w['byteLength'] and a.get('byteOffset',0)==0 and w.get('byteStride',x.dtype.itemsize*4)==x.dtype.itemsize*4 and sum(R[k]==ai for R,k in refs(d))==1 and sum(v['bufferView']==vi for v in d['accessors'])==1
       assert not any(v['bufferView']==vi for v in d.get('images',[]))
       assert x[pair[:,0]].tobytes()==s[pair[:,1]].tobytes() and x[protected].tobytes()==s[protected].tobytes()
       assert S(f)==r['actualJointArraySHA256'if label=='J'else'actualWeightArraySHA256']
       # Original GLB includes per-slot min/max descriptors: update only these
       # two fields if necessary to match the actual selected native array.
       for key,op in [('min',np.min),('max',np.max)]:
          if key in a:a[key]=op(x,axis=0).tolist()
       off=w.get('byteOffset',0);b[off:off+len(raw)]=raw
       changed[attr]={'actualChangedAccessor':ai,'actualChangedBufferView':vi,'actualNewRawSHA256':S(f),'actualRawChangedRows':int(np.any(x.view('u1').reshape(len(x),-1)!=s.view('u1').reshape(len(s),-1),axis=1).sum()),'actualMinMaxJSON':{k:a[k]for k in ('min','max')if k in a}}
    rr[n]={'actualHelper':r,'actualChangedNativeArrays':changed,'actualLegalTargetIDsSHA256':jq['actualLegalTargetRowIDsSHA256'],'actualProtectedExteriorRawIDSSHA256':jq['actualProtectedExteriorAndOuterRimRawIDsSHA256']}
 out=D/'candidate.glb';assert not out.exists();write(out,d,bytes(b))
 (D/'candidate-receipt.json').write_text(json.dumps({'scope':'Original standard native source A untouched. B exact source-owned exterior J/W copied to legal paired inner and its original raw duplicate rim rows only. Original global bind, all selected and outside geometry P/N/I/UV, native skin/animation, other owner and metadata exact. Only changed J/W buffer data and necessary own descriptor min/max.','actualSourceSHA256':SH,'actualCandidateSHA256':S(out),'actualSourceFileBytes':SRC.stat().st_size,'actualCandidateFileBytes':out.stat().st_size,'actualQualificationSHA256':S(D/'qualification.json'),'actualPreregSHA256':S(D/'prereg.sha256'),'actualAssignmentReceiptSHA256':S(D/'assignment-receipt.json'),'actualBuildSeconds':time.monotonic()-t0,'shells':rr},indent=2,allow_nan=False)+'\n')
 print('candidate',S(out),rr,flush=True)
