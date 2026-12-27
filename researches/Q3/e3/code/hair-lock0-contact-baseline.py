import json,sys,numpy as np
from pathlib import Path
from collections import Counter
sys.path.insert(0,__import__('os').environ['ANIMAKER_QA_DIR']);from strict_crossing_gate import exact
D=Path(__import__('os').environ['MANJU_E3_WORKDIR']);B=D/'rear85-final-audit';A=json.load(open(B/'mesh-audit-input.json'));H=json.load(open(B/'head-geometry.json'));G=json.load(open(B/'garment-geometry.json'));N=A['names']+['HEAD']+[g['name']for g in G];P=[np.asarray(x,np.float32).astype(float)for x in A['P']]+[np.asarray(H['vertices'],np.float32).astype(float)]+[np.asarray(g['P'],np.float32).astype(float)for g in G];F=[np.asarray(x)for x in A['F']]+[np.asarray(H['faces'])]+[np.asarray(g['F'])for g in G];labels=np.repeat(np.arange(len(F)),[len(f)for f in F]);loc=np.concatenate([np.arange(len(f))for f in F]);off=np.cumsum([0]+[len(v)for v in P]);allF=np.concatenate([f+off[i]for i,f in enumerate(F)])
def pairs(V):
 q=exact(np.concatenate(V),allF,labels==45);return {(int(i),int(loc[a]),int(j),int(loc[b]))for(a,b),(i,j)in zip(q,labels[q])}
base=pairs(P);print(len(base),Counter(N[j if i==45 else i]for i,x,j,y in base));faceidx=[x if i==45 else y for i,x,j,y in base];verts=F[45][faceidx].ravel();count=Counter(np.minimum(36,verts//12));print('ring touched old pair faces',dict(sorted(count.items())))
json.dump({'count':len(base),'pairs':sorted(base),'contactRingCounts':{int(k):int(v) for k,v in sorted(count.items())}},open(D/'hair-lock0-contact-baseline.json','w'),indent=1)
