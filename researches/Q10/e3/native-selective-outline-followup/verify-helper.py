"""Actual 19 frozen native buffers: exact optional helper parity, no fit or new scoring."""
from pathlib import Path
import json,hashlib,numpy as np
from selective_outline import selective_outline_mask
D=Path(__file__).parent
S=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
J=lambda p:json.load(open(D/p))
q=J('source-qualification.json');rec=J('held-render/receipt.json');res=J('evaluation/result.json')
assert res['actualHeldCaptureSHA256']==S(D/'held-render/receipt.json')
rows=[]
for k in rec['records']:
    c=k['sourceCase'];i=c['id'];a=D/'held-render'/f'{i}.npz'
    assert S(a)==rec['actualFrameNPZSHA256'][i]
    a=np.load(a);m=np.load(D/'evaluation'/f'{i}-outline-masks-private.npz')
    owner=a['owner'][:,:,0].astype(int)+256*a['owner'][:,:,1].astype(int)
    v=a['depth'].astype(float)
    d=v[:,:,0]/256+v[:,:,1]/65536+v[:,:,2]/16777216+v[:,:,3]/(255*16777216)
    Z=k['actualCamera']['near']+d*(k['actualCamera']['far']-k['actualCamera']['near'])
    n=a['normal'][:,:,:3].astype(float)/127.5-1.
    n/=np.maximum(np.linalg.norm(n,axis=-1,keepdims=True),1e-20)
    out=selective_outline_mask(owner,Z,n,m['protected'],m['roi'],q['roles'][c['role']]['actualHeadSkinHeightM'])
    x=int(np.count_nonzero(out!=m['B']))
    assert x==0,i
    rows.append({'id':i,'actualFineShape':list(out.shape),'actualTrueInkPx':int(out.sum()),'exactFrozenBMaskXOR':x,'maskSHA256':hashlib.sha256(out.tobytes()).hexdigest()})
g={'actualFrozenResultSHA256':S(D/'evaluation/result.json'),'actualHelperSHA256':S(D/'selective_outline.py'),'actualNoNewRenderingScoring':True,'actualCases':rows,'actualExactCases':len(rows)}
(D/'helper-parity.json').write_text(json.dumps(g,indent=2)+'\n')
print('helper parity',len(rows),'exact masks',S(D/'helper-parity.json'))
