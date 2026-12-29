"""One exclusive native IBM view dedup. No original skin, accessor or JOINTS identity change."""
from source import *
from copy import deepcopy
import struct
def align4(x):return (x+3)&~3
def compact(data,role,f):
 g,rows,order,pad,unused=analyze(data,role);d=deepcopy(g.doc);original=d['bufferViews'];canon=rows[0]['originalViewID'];drop={r['originalViewID']for r in rows if r['isRedundantPayload']};keep=[i for i in range(len(original))if i not in drop];mapping={i:j for j,i in enumerate(keep)}
 for i in drop:mapping[i]=mapping[canon]
 # Keep each original ACCESSOR and SKIN index/metadata; only its bufferView reference
 # may be remapped. Every remaining source view retains its physical payload.
 for a in d['accessors']:a['bufferView']=mapping[a['bufferView']]
 for im in d.get('images',[]):im['bufferView']=mapping[im['bufferView']]
 d['bufferViews']=[deepcopy(original[i])for i in keep];n=0;layout=[]
 for i in order:
  if i in drop:continue
  v=d['bufferViews'][mapping[i]];n=align4(n);v['byteOffset']=n;layout.append(i);n+=v['byteLength']
 d['buffers'][0]['byteLength']=n;binc=align4(n);j=json.dumps(d,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode();j+=b' '*(-len(j)%4)
 with f.open('xb')as o:
  o.write(struct.pack('<4sII',b'glTF',2,28+len(j)+binc));o.write(struct.pack('<II',len(j),0x4e4f534a));o.write(j);o.write(struct.pack('<II',binc,0x004e4942));cursor=0
  for i in layout:
   v=d['bufferViews'][mapping[i]];o.write(b'\0'*(v['byteOffset']-cursor));b=g.view(i);assert len(b)==v['byteLength'];o.write(b);cursor=v['byteOffset']+len(b)
  assert cursor==n;o.write(b'\0'*(binc-cursor))
 return {'actualSourceSHA256':H(data),'actualCandidateSHA256':S(f),'actualSourceFileBytes':len(data),'actualCandidateFileBytes':f.stat().st_size,'actualSourceBINBytes':g.doc['buffers'][0]['byteLength'],'actualCandidateBINBytes':n,'actualOriginalSkinCount':len(g.doc['skins']),'actualCandidateSkinCount':len(d['skins']),'actualOriginalAccessorCount':len(g.doc['accessors']),'actualCandidateAccessorCount':len(d['accessors']),'actualOriginalViewCount':len(original),'actualCandidateViewCount':len(d['bufferViews']),'actualOriginalSelectedExclusiveViewRoster':rows,'actualDroppedDuplicateOldViewIDs':sorted(drop),'actualPreservedCanonicalOldViewID':canon,'actualNewCanonicalViewID':mapping[canon],'actualOriginalAllAccessorIDsRetained':True,'actualPreservedUnusedAccessorIDs':unused,'actualLogicalIBMByteSavings':sum(x['actualViewBytes']for x in rows if x['isRedundantPayload']),'actualOriginalAllNativeSkinIDsRetained':True,'actualExclusiveStreamingWrite':True,'actualOldViewToNewViewMapSHA256':digest(np.asarray([mapping[i]for i in range(len(original))],'<i8'))}
if __name__=='__main__':
 check_lock('qualification-lock.sha256');check_lock('prereg.sha256');q=J(D/'qualification.json');O=D/'candidates';O.mkdir(exist_ok=False);r={}
 for role,s in SOURCE.items():
  t=time.perf_counter();p=s['path'];assert S(p)==s['sha'];row=compact(p.read_bytes(),role,O/f'{role}.glb')
  assert row['actualOriginalSelectedExclusiveViewRoster']==q['roles'][role]['actualOriginalSelectedExclusiveViewRoster'];row['actualWritingWallSeconds']=time.perf_counter()-t;r[role]=row
  print(role,row['actualCandidateSHA256'],row['actualSourceFileBytes']-row['actualCandidateFileBytes'],row['actualLogicalIBMByteSavings'],flush=True)
 dump(D/'candidate-receipt.json',{'scope':'One candidate each, only duplicate physical IBM payload views removed with source original accessors and all source skin IDs preserved. Every retained source payload untouched, no pose or held evaluation.','actualPreregSHA256':S(D/'prereg.sha256'),'actualQualificationSHA256':S(D/'qualification.json'),'roles':r})
