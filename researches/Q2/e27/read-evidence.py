import json
from pathlib import Path
p=Path(__file__).resolve().parent
r=json.loads((p/'evaluation-summary.json').read_text())
q=json.loads((p/'receipts/physical.json').read_text())
print('Actual scoped source fidelity',r['gates'])
print('Actual native triangles',r['nativeGLB']['triangles'],'native morphs',r['nativeGLB']['morphNames'])
for v in r['views']:
 print(v['yaw'],v['lowerBandMaskIoUDescriptive'],v['centralVisibleSkinDepth']['coverage'],v['centralVisibleSkinDepth']['signedNearErrorMM']['p95Abs'])
for state in q['rows']:print('native actual',state['key'],state['skinSelfStrictPairs'],state['skinXopticsStrictPairs'],state['skinXoralStrictPairs'])
print('Existing evidence board receipts/board.jpg')
