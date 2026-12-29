from source import *
import time
from datetime import datetime,timezone
if __name__=='__main__':
 for line in (D/'qualification-lock.sha256').read_text().splitlines():
  h,p=line.split(maxsplit=1);assert S(D/p)==h
 for line in (D/'source-dependencies.sha256').read_text().splitlines():
  h,p=line.split(maxsplit=1);assert S(Path(p))==h
 t=time.perf_counter();out={}
 for role,(p,h,pn,T,V)in SOURCE.items():
  d,rows,_=analyze(role,p.read_bytes())
  prior0=Path('${ANIMAKE_Q9_E68_ORIGINAL_STUDY}'if role in ROLE else '${ANIMAKE_Q9_E61_ORIGINAL_STUDY}')/'held-render/receipt.json'
  prior=J(prior0);k=role+('-A'if role in ROLE else '-F32');assert prior['inputSHA256'][k]==h
  rr=prior['roles'][k]
  assert rr['actualNativeMeshCount'if role in ROLE else 'actualMeshCount']==pn and rr['actualNativeT'if role in ROLE else 'actualT']==T and rr['actualNativeV'if role in ROLE else 'actualV']==V
  n=sum(v['actualUsedVertices']for v in rows);m={k:sum(v['actualOriginalCacheMisses'][k]for v in rows)for k in METRICS}
  head=(m['LRU16']-n)/m['LRU16']
  g={'allActualOriginalStreamsQualified':len(rows)==pn,'actualOriginalTriangleCountEnough':T>=1000,'actualSourceLRU16CompulsoryBoundHeadroomEnough':head>=.2,'exactPreviousOrdinarySourceInputAndOwnerCounts':True}
  out[role]={'sourceSHA256':h,'actualWholeFileBytes':p.stat().st_size,'actualOriginalRawNodes':len(d['nodes']),'actualOriginalPrimitiveStreams':len(rows),'actualOriginalTriangleCount':T,'actualOriginalDeclaredRawVertices':V,'actualUsedRawVerticesPerPrimitiveSum':n,'actualOriginalSimulatedMisses':m,'actualOriginalACMR':{k:v/T for k,v in m.items()},'actualLRU16TheoreticalHeadroomFraction':head,'actualAuthoritativeOriginalStockSourceReceiptSHA256':S(prior0),'actualKnownOrdinarySourcePoseCasesCount':sum(x.get('role')==role and x.get('arm')=='A' if role in ROLE else x.get('arm')==k for x in prior['records']),'actualOriginalDrawNamespace':[(v['nodeID'],v['meshID'],v['primitiveID'])for v in rows],'gates':g,'qualified':all(g.values()),'actualRows':rows}
  print(role,T,n,m,head,max(v['actualMaximumCornerUseCount']for v in rows),g,flush=True)
 q={'scope':'Source-only actual original index streams and prior exact original ordinary renderer readback. No reorder candidate, new pose or held assessment. Compulsory lower bound is not achievable guarantee. LRU/FIFO CPU model not measured GPU cache. Original opacity at glTF material/ordinary stock semantics.','roles':out,'qualified':all(x['qualified']for x in out.values()),'actualSourceQualificationWallSeconds':time.perf_counter()-t}
 dump(D/'qualification.json',q);print('qualification',q['qualified'],S(D/'qualification.json'),q['actualSourceQualificationWallSeconds'])
