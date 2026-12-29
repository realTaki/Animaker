"""Descriptive actual native blink change evidence; no new gate or rendering."""
from pathlib import Path
import hashlib,json,numpy as np
D=Path(__file__).parent;S=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
rec=json.load(open(D/'held-render/receipt.json'));d={x['id']:x for x in rec['records']};q=[]
for i in range(4):
    ia=f'Willow-blink-{i}';ib=f'Willow-blink-{i+1}'
    x=D/'held-render'/f'{ia}.npz';y=D/'held-render'/f'{ib}.npz'
    assert S(x)==rec['actualFrameNPZSHA256'][ia] and S(y)==rec['actualFrameNPZSHA256'][ib]
    a=np.load(x);b=np.load(y);p=np.load(D/'evaluation'/f'{ia}-outline-masks-private.npz');n=np.load(D/'evaluation'/f'{ib}-outline-masks-private.npz')
    q.append({'from':ia,'to':ib,'actualClipTimes':[d[ia]['sourceCase']['time'],d[ib]['sourceCase']['time']],'actualActiveNativeMorphMeshes':[d[ia]['actualActiveMorphMeshes'],d[ib]['actualActiveMorphMeshes']],'actualChangedPixels':{k:int(np.any(a[k]!=b[k],axis=-1).sum())for k in ['color','depth','owner','normal']},'actualChangedMasks':{k:int(np.count_nonzero(p[k]!=n[k]))for k in ['optical','A','B']}})
    assert q[-1]['actualChangedPixels']['color']>0 and q[-1]['actualChangedMasks']['optical']>0
(D/'motion-readback.json').write_text(json.dumps({'scope':'Descriptive actual source blink movement evidence, no numerical gate change.','actualHeldReceiptSHA256':S(D/'held-render/receipt.json'),'pairs':q},indent=2)+'\n')
