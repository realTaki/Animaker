"""Additional actual independent ordinary native consumer parity and final locked gates."""
from source import *
def J(p):return json.load(open(D/p))
if __name__=='__main__':
 c=cfg();p,z=source();r=J('result.json');b=J('held-render/receipt.json');cf=J('render-config.json');cr=J('candidate-receipt.json');assert r['actualCandidateFreezeSHA256']==S(D/'candidate-freeze.sha256')and b['inputSHA256']=={'Target':EXPECTED['native'],**{a:v['actualCandidateSHA256']for a,v in cr['arms'].items()}}
 assert len(b['records'])==18 and len({x['id']for x in b['records']})==18 and set(b['actualFrameNPZSHA256'])=={x['id']for x in b['records']}
 models={'Target':p,**{a:PosedGLB(D/'candidates'/f'{a}.glb')for a in ('A','B')}};per=[]
 for ca in cf['cases']:
    rows={a:next(v for v in b['records']if v['id']==a+'-'+ca['id'])for a in models};assert all(v['actualCamera']==rows['Target']['actualCamera']for v in rows.values())
    errors={}
    for a,m in models.items():
      name=cf['morphNames'][a];p0,_=name_pose(m,z,{name:1.0},ca);f=D/'held-render'/f'{a}-{ca["id"]}.npz';assert S(f)==b['actualFrameNPZSHA256'][a+'-'+ca['id']]
      native=np.load(f)['world'];v=p0[z['inv']];assert native.shape==v.shape
      errors[a]=float(np.linalg.norm(native.astype(float)-v,axis=1).max()*1000)
    per.append({'actualCase':ca,'actualNativeConsumerIndependentDirectAllVertexWorldMaxMm':errors,'actualCommonCameraExact':True})
 # One appended morph only, source original 98 retained. Visual is descriptive.
 accept=all(max(x['actualNativeConsumerIndependentDirectAllVertexWorldMaxMm'].values())<=.05 for x in per) and all(len(x['actualMorphNames'][0])==(98 if a=='Target'else 99) and cf['morphNames'][a]in x['actualMorphNames'][0]for a,x in b['roles'].items())
 out={**r,'actualPreConsumerGeometryResultSHA256':S(D/'result.json'),'actualNativeConsumerReceiptSHA256':S(D/'held-render/receipt.json'),'actualOrdinaryConsumerCases':per,'actualNativeConsumerRoles':b['roles'],'actualConsumerScope':'Source author target and A/B append-only real glTF native morph applied by standard Three GLTFLoader. Ordinary stock color/clay/wire fixed held rest views and actual existing Combined native diagnostic clip pose. Labels and expected native geometry verify actual full raw world reader, not inferred image.'}
 out['gates']={**r['gates'],'G7 actual standard GLTFLoader original/native morph applied, independent direct native full world parity max<=.05mm every stock case and original 98/additional1 target counts':accept};out.update(passed=sum(out['gates'].values()),total=len(out['gates']),strictPass=all(out['gates'].values()))
 (D/'final-result.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n');print('native parity',per,'GATES',out['gates'],out['passed'],out['total'],flush=True)
