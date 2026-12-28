import json,numpy as np
from PIL import Image
from pathlib import Path
a=np.array(Image.open('study/baseline-actual.png').convert('RGB'));b=np.array(Image.open('study/jaw-candidate-actual.png').convert('RGB'))
p=json.load(open('study/jaw-eligible.json'));actual=[]
for r in p['eligibleRows']:
 i=r['cam']; y=r['row'];k=r['side'];s=r['source']; vals=[]
 for v in (a,b):
  im=v[2600+y,i*480:(i+1)*480];m=(im[:,0]>128)&(im[:,2]<80);x=np.flatnonzero(m);vals.append(int(x[-1]if k else x[0]) if len(x) else None)
 actual.append({**r,'stockOld': vals[0], 'stockNew':vals[1]})
assert all(x['oldPixel']==x['stockOld']for x in actual)
def stats(rows):
 return dict(count=len(rows),old=float(np.mean([abs(x['stockOld']-x['source'])for x in rows])),new=float(np.mean([abs(x['stockNew']-x['source'])for x in rows])))
d={'fitActual':stats([x for x in actual if x['fit']]),'regressionActual':stats([x for x in actual if not x['fit']]),'actualPerView':{str(i):stats([x for x in actual if x['cam']==i])for i in range(6)},'rows':actual}
Path('study/jaw-stock-observations.json').write_text(json.dumps(d,indent=2))
print({k:v for k,v in d.items()if k!='rows'})
