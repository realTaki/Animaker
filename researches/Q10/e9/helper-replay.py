"""Actual frozen14 case masks, exact runtime-only operator replay; no new scoring."""
from pathlib import Path
import ast,json,hashlib
import numpy as np
from shadow_bias import masks
D=Path(__file__).parent;S=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();r=json.load(open(D/'evaluation/result.json'));a=json.load(open(D/'held-render/receipt.json'));recs={z['id']:z for z in a['records']}
assert S(D/'held-render/receipt.json')==r['actualHeldCaptureSHA256']
# Exact implementation of runtime visible receiver coordinates, not the evaluator or truth.
f=next(x for x in ast.parse((D/'evaluate.py').read_text()).body if isinstance(x,ast.FunctionDef)and x.name=='runtime_receivers')
ns={'np':np};exec(compile(ast.Module(body=[f],type_ignores=[]),'<frozen_runtime_receiver>','exec'),ns)
res=[]
for z in r['results']:
 i=z['id'];k=recs[i];buf=D/'held-render'/f'{i}.npz';assert S(buf)==a['actualFrameNPZSHA256'][i]
 v=np.load(buf);m=np.load(D/'evaluation'/f'{i}-private-mask.npz');w=D/'held-private'/i
 map=np.fromfile(w/'light-depth.bin','<f8').reshape(256,256);assert S(w/'light-depth.bin')==z['actualNativeGeometry']['actualRawReceiptSHA256']['light-depth.bin']
 q=np.fromfile(w/'rays.bin','<f8').reshape(-1,16);xx,yy=q[:,:2].astype(int).T;axes=z['actualNativeGeometry']['actualLightAxes'];p,n=ns['runtime_receivers'](v,yy,xx,k['actualCamera'],axes)
 row={'case':i,'actualRuntimeBufferSHA256':S(buf),'actualLightMapSHA256':S(w/'light-depth.bin'),'actualFrozenQualifiedMaskPixels':int(m['domain'].sum()),'arms':{}}
 for arm in ['A','B']:
  pred,inside,delta,plane=masks(map,p,n,axes['texelM'],arm);out=np.zeros(m['domain'].shape,bool);out[yy,xx]=pred;out&=m['domain'];xor=int(np.count_nonzero(out!=m[arm]));assert xor==0,(i,arm)
  row['arms'][arm]={'exactFrozenMaskXOR':xor,'actualPredMaskSHA256':hashlib.sha256(out.tobytes()).hexdigest()}
 res.append(row)
(D/'helper-replay.json').write_text(json.dumps({'scope':'Actual identical native held source shadow operator masks from raw locked map and native Gbuffer, no direct truth inputs or new score or rendering.','actualResultSHA256':S(D/'evaluation/result.json'),'actualShadowBiasHelperSHA256':S(D/'shadow_bias.py'),'actualExactCases':len(res),'rows':res},indent=2)+'\n')
print('exact native matched masks',len(res)*2,S(D/'helper-replay.json'))
