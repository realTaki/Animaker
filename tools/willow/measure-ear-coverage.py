"""Actual ordinary-loader visible ear masks, not reference-camera truth.
The hidden-hair render is a diagnostic only; accepted geometry is full hair.
"""
from pathlib import Path
import json,hashlib,sys,collections
import numpy as np
from PIL import Image
old,new,oldmeta,newmeta,profile,out=map(Path,sys.argv[1:])
H=lambda f:hashlib.sha256(f.read_bytes()).hexdigest();A,B=json.loads(oldmeta.read_text()),json.loads(newmeta.read_text())
assert A['assetSHA']==H(old)and B['assetSHA']==H(new)and A['ids']==B['ids']
ids=A['ids']
def read(q,meta,a,hair):
 r=[i for i in q['captures']if i['time']==a['time'] and i['hair']==hair];assert len(r)==1
 z=r[0];assert z['camera']==a['camera']and z['crop']==a['crop'];f=Path(z['file']);assert f.name==str(f)
 p=meta.parent/f;assert H(p)==z['sha256'];i=np.asarray(Image.open(p).convert('RGB'));assert i.shape==(900,900,3);return i,z['sha256']
rows=[]
for a in json.loads(profile.read_text())['observations']:
 bare,h0=read(A,oldmeta,a,False);prior,h1=read(A,oldmeta,a,True);current,h2=read(B,newmeta,a,True)
 row={'time':a['time'],'imagesSHA':[h0,h1,h2],'ears':[]}
 for side in ['-1','1']:
  colors=[list(map(int,c.split(',')))for c,n in ids.items()if n in ['Auricle '+side,'Inner ear helix '+side,'Inner ear cup '+side]]
  mask=lambda i:np.logical_or.reduce([(i==c).all(2)for c in colors])
  M,N,Q=map(mask,[bare,prior,current]);lost=M&~N;cnt=collections.Counter(tuple(x)for x in prior[lost]);occluders={ids.get(','.join(map(str,k)),str(k)):v for k,v in cnt.most_common()}
  row['ears'].append({'side':side,'barePixels':int(M.sum()),'priorFullPixels':int(N.sum()),'currentFullPixels':int(Q.sum()),'responsiblePriorOcclusion':occluders})
 rows.append(row);print(row['time'],row['ears'])
out.write_text(json.dumps({'oldSHA':A['assetSHA'],'newSHA':B['assetSHA'],'scope':'Source registered cameras approximate; actual visible ear RGB IDs only, with hidden hair render used for diagnosis. No claims about true original-camera geometry.','observations':rows},indent=2)+'\n')
