"""Write a new GLB exclusively, streaming compact view payloads. No source mutation."""
from source_qualified import *
from copy import deepcopy
import struct
def align4(x):return (x+3)&~3
def compact(data,output):
 g,rows,order,pad,allidx,unused=analyze(data);d=deepcopy(g.doc);selected={r['bufferViewID']:r for r in rows};start=time.monotonic();size=0
 for i in order:
    v=d['bufferViews'][i];size=align4(size);v['byteOffset']=size
    if i in selected:
        r=selected[i];v['byteLength']=r['actualNewLogicalByteCount'];d['accessors'][r['accessorID']]['componentType']=5123
    size+=v['byteLength']
 d['buffers'][0]['byteLength']=size;binc=align4(size)
 j=json.dumps(d,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode('utf-8');j+=b' '*((-len(j))%4)
 # Exclusive output stream; original views remain in original physical order and accessor/view ID roster stays unchanged.
 with output.open('xb')as w:
    w.write(struct.pack('<4sII',b'glTF',2,28+len(j)+binc));w.write(struct.pack('<II',len(j),0x4e4f534a));w.write(j);w.write(struct.pack('<II',binc,0x004e4942))
    p=0
    for i in order:
       v=d['bufferViews'][i];w.write(b'\0'*(v['byteOffset']-p))
       if i in selected:
          x=g.array(selected[i]['accessorID']);raw=np.asarray(x,'<u2').tobytes();require(np.array_equal(np.frombuffer(raw,'<u2').astype('<u4'),x.ravel()),'Index cast numeric mismatch')
       else:raw=g.view(i)
       require(len(raw)==v['byteLength'],'Output view size mismatch');w.write(raw);p=v['byteOffset']+len(raw)
    require(p==size,'BIN cursor mismatch');w.write(b'\0'*(binc-p))
 r={'actualSourceSHA256':sha(data),'actualCandidateSHA256':S(output),'actualSourceFileBytes':len(data),'actualCandidateFileBytes':output.stat().st_size,'actualSourceBINBytes':g.doc['buffers'][0]['byteLength'],'actualCandidateBINBytes':size,'actualSelectedStreams':rows,'actualSelectedIndexCount':sum(v['actualCount']for v in rows),'actualTheoreticalIndexByteSavings':sum(v['actualTheoreticalByteSavings']for v in rows),'actualPreservedUnreferencedAccessorIDs':unused,'actualOriginalAccessorsPreservedCount':len(d['accessors']),'actualOriginalBufferViewsPreservedCount':len(d['bufferViews']),'actualWritingWallSeconds':time.monotonic()-start,'actualOutputWasExclusiveStreaming':True}
 return r
if __name__=='__main__':
 for line in (D/'prereg.sha256').read_text().splitlines():
    h,p=line.split(maxsplit=1);require(S(D/p)==h,'Prereg source changed'+p)
 q=json.load(open(D/'qualification.json'));O=D/'candidates';O.mkdir(exist_ok=False);out={}
 for role,v in SOURCE.items():
    require(S(v['path'])==v['sha'],'Actual source hash changed');data=v['path'].read_bytes();r=compact(data,O/(role+'.glb'));require(r['actualSelectedStreams']==q['roles'][role]['actualSourceQualifiedSelectedStreams'],'Different source qualified stream list');out[role]=r;print(role,r,flush=True)
 (D/'candidate-receipt.json').write_text(json.dumps({'scope':'Exactly one streaming standard GLB index width downcast, no source propagation/change. Exclusive original candidate output; all source accessor and view IDs retained; nonselected complete view bytes exact. Buffer offsets/layout/padding alone relocate.','actualPreregSHA256':S(D/'prereg.sha256'),'actualQualificationSHA256':S(D/'qualification.json'),'roles':out},indent=2)+'\n')
