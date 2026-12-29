"""Read frozen actual native candidates/author source to localize residual. No fitting or changes."""
from source import *
from raster import project
from collections import Counter
def J(k):return json.load(open(D/k))
r=J('final-result.json');assert r['actualCandidateFreezeSHA256']==S(D/'candidate-freeze.sha256')
c=cfg();p,z=source();cr=J('candidate-receipt.json');rows={k:PosedGLB(D/'candidates'/f'{k}.glb')for k in 'AB'}
T,_=name_pose(p,z,{c['target']:1});native={a:name_pose(v,z,{cr['arms'][a]['actualNativeAddedTargetName']:1})[0]for a,v in rows.items()}
P=z['P'];left=z['leftMask'];d=np.linalg.norm(native['B']-T,axis=1)*1000;ids=np.flatnonzero(left);i=int(ids[d[ids].argmax()]);bad=ids[d[ids]>5];heel=left&(P[:,2]<=0);fore=left&(P[:,2]>=.055)
ratios={k:float(np.sum(d[m]**2)/np.sum(d[left]**2))for k,m in [('heelZle0',heel),('forefootZge55mm',fore),('middle',left&~heel&~fore)]}
q={'scope':'Descriptive frozen candidate localization only, after held result. Exact native physical source vertex IDs, no new function fit or gate. Residual in actual source left foot and true author shape, not source shape inferred from silhouettes.',
'actualResultSHA256':S(D/'final-result.json'),'actualMaximumErrorOriginalSourcePhysicalVertexID':i,'actualSourceNeutralVertexM':P[i].tolist(),'actualAuthorTargetVertexM':T[i].tolist(),'actualCandidateAVertexM':native['A'][i].tolist(),'actualCandidateBVertexM':native['B'][i].tolist(),'actualBMaximumErrorMm':float(d[i]),'actualLeftFootAbove5mmVertices':int(len(bad)),'actualAbove5mmOriginalNeutralHeelCount':int((P[bad,2]<=0).sum()),'actualLeftHeelNeutralVertexCount':int(heel.sum()),'actualLeftForefootNeutralVertexCount':int(fore.sum()),'actualSquaredErrorFractionByNativeRestRegion':ratios,'actualDirectDiagnosticPoseSourceGeometrySHA256':{x['id']:digest(name_pose(p,z,{c['target']:1},x)[0].astype('<f8'))for x in c['heldPoseCases']}}
# Project actual native vertices through actual captured cameras, including possible occlusion; markers are diagnostics, not proof of actual visible correspondent.
b=J('held-render/receipt.json');k='other-side';out={}
for a,G in [('Target',T),('A',native['A']),('B',native['B'])]:
 cam=next(v['actualCamera'] for v in b['records'] if v['id']==a+'-'+k);C={'raster':{'resolution':480,'spanM':cam['spanM'],'target':cam['target']}};v={'toward':cam['towardCamera'],'right':cam['right'],'up':cam['up']}
 out[a]={'xy':project(G[[i]],C,v)[0].tolist(),'actualCamera':cam}
q['actualOrthographicCapturedCameraProjectionAtMaxResidual']=out
(D/'residual-diagnostic.json').write_text(json.dumps(q,indent=2)+'\n')
print(q)
