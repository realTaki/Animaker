"""Check the authored closed-smile role deformation on actual low-cage
coordinates, while the portable production map samples common subdivided
skin and material partition positions so identical seams stay identical."""
import json,math
from pathlib import Path
p=Path(__file__).resolve().parents[2]/'scratch/willow/profile'
profile=json.loads((p/'closed-smile-profile.json').read_text());a=profile['parameters'];d=json.loads((p/'head-expression-cage.json').read_text())
def ss(x,lo,hi):
 t=max(0,min(1,(x-lo)/(hi-lo)));return t*t*(3-2*t)
def f(v):
 x,y,z=v;dy=y-a['centerY'];w=(1-ss(abs(x),a['innerX'],a['outerX']))*(1-ss(abs(dy),a['innerY'],a['outerYAbove'] if dy>0 else a['outerY']))*ss(z,a['backZ'],a['frontZ'])
 xx=x*(1+w*(a['widthScale']-1));yy=y+w*((a['gapScale']-1)*dy+a['cornerRise']*min(1.5,abs(x/a['cornerX'])**a['curvePower']));zz=z
 return [xx,yy,zz]
v=[f(v)for v in d['neutral']];assert len(v)==d['vertexCount'] and all(math.isfinite(x)for row in v for x in row)
loop=d['mouthLoop'];v0=[d['neutral'][j]for j in loop];v1=[v[j]for j in loop]
span=lambda v:max(x[0]for x in v)-min(x[0]for x in v)
print('Same fixed low-cage indices:',len(v),'vertices and',len(d['faces']),'quads; mouth width ratio',span(v1)/span(v0))
