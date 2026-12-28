"""Exchange the actual quad controls with DCCs without mistaking a
triangulated run-time glTF for an authoring cage. An edited OBJ may move
points only; correspondence and all outer/semantic rings are retained.
"""
import json,math
from pathlib import Path
def write_obj(cage,path):
 v=cage['vertices'];f=cage['faces'];regions=cage.get('faceRegions',['Skin']*len(f));out=['# Rest-space quad control mesh; units: metres. Preserve vertex order.']
 out+=['v '+' '.join(format(float(x),'.12g') for x in p) for p in v];last=None
 for a,q in zip(regions,f):
  if a!=last:out.append('g '+a.replace(' ','_'));last=a
  out.append('f '+' '.join(str(i+1) for i in q))
 Path(path).write_text('\n'.join(out)+'\n')
def read_edits(cage,path):
 v=[];f=[]
 for row in Path(path).read_text().splitlines():
  s=row.strip().split()
  if not s or s[0].startswith('#'):continue
  if s[0]=='v':
   xyz=list(map(float,s[1:4]))
   if len(xyz)!=3 or not all(map(math.isfinite,xyz)):raise ValueError('invalid edited point')
   v.append(xyz)
  if s[0]=='f':f.append([int(x.split('/')[0])-1 for x in s[1:]])
 if len(v)!=len(cage['vertices']) or f!=cage['faces']:raise ValueError('Changed vertex ordering/connectivity: an explicit semantic rebind is required')
 return {**cage,'vertices':v}
if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser();p.add_argument('action',choices=['export','import']);p.add_argument('cage',type=Path);p.add_argument('obj',type=Path);p.add_argument('--out',type=Path);a=p.parse_args();g=json.loads(a.cage.read_text())
 if a.action=='export':write_obj(g,a.obj)
 else:
  if a.out is None or a.out.resolve()==a.cage.resolve():p.error('write edited data to a distinct --out path')
  a.out.write_text(json.dumps(read_edits(g,a.obj),separators=(',',':'))+'\n')
