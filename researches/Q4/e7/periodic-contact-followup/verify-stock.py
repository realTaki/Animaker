"""Actual ordinary Three GLTFLoader + Mixer readback of 144 native selected pose arrays."""
from pathlib import Path
import hashlib,json,base64,numpy as np
D=Path(__file__).parent;E=D/'evaluation';sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
r=json.load(open(E/'physical-result.json'));s=json.load(open(D/'stock.json'));n=json.load(open(E/'native-positions-private.json'));assert sha(D/'stock.png')==s['screenshotSHA256'] and s['inputSHA256']['target']==sha(D/'candidate-native.glb')
assert r['actualNativePositionSHA256']==sha(E/'native-positions-private.json')
assert set(n)==set(s['nativeStates']);rows=[]
for k,z in n.items():
 for a,q in z.items():
  for j,p in q.items():
   obj=s['nativeStates'][k][a][j];x=np.frombuffer(base64.b64decode(obj['base64Float32']),dtype='<f4').astype(float).reshape(-1,3);y=np.asarray(p);assert x.shape==y.shape
   d=np.linalg.norm(x-y,axis=1);rows.append({'heldIndex':int(k),'arm':a,'node':int(j),'actualV':len(y),'actualT':obj['T'],'actualMaxWorldDeltaM':float(d.max()),'actualRMSWorldDeltaM':float(np.sqrt(np.mean(d*d)))})
mx=max(x['actualMaxWorldDeltaM']for x in rows);names=[a[0]for a in s['clips']]
out={'scope':'Actual ordinary Three r179 GLTFLoader+AnimationMixer, 9 fixed prospective held subframe states x 2 actions x 8 selected meshes, CPU getVertexPosition and world coordinates, Float32 capture. Direct native exact evaluator comparison. PHX not Blender roundtrip. Native original glTF geometry unchanged, no image edits.','actualNativeCaptureSHA256':sha(D/'stock.json'),'actualStockScreenshotSHA256':sha(D/'stock.png'),'actualDirectNativePoseSHA256':sha(E/'native-positions-private.json'),'actualCandidateSHA256':sha(D/'candidate-native.glb'),'actualClips':s['clips'],'actualNodeMapping':s['nodeMapping'],'actualNativeArrays':len(rows),'actualTotalNativeVertexPoses':sum(x['actualV']for x in rows),'actualMaxWorldDeltaM':mx,'actualOriginalAndNewActionsRecognized':len(names)==15 and 'Q4e7_new_A_RestAxis_Walk'in names and 'Q4e7_new_C_Periodic_Walk'in names,'actualG6':bool(mx<=.0001 and len(rows)==144 and len(names)==15 and 'Q4e7_new_A_RestAxis_Walk'in names and 'Q4e7_new_C_Periodic_Walk'in names),'actualNativeCaptureWallSeconds':s['wallSeconds'],'rows':rows}
(D/'stock-readback-compact.json').write_text(json.dumps(out,indent=2)+'\n')
print({k:v for k,v in out.items()if k not in ('rows','actualClips','actualNodeMapping')})
