from pathlib import Path
import sys,json,time,itertools,hashlib,argparse
from collections import Counter
import numpy as np
D=Path(__file__).resolve().parent.parent;sys.path.insert(0,str(D/'frozen-kit/base/qa'))
from posed_glb import PosedGLB
from strict_crossing_gate import exact,cross_exact
p=argparse.ArgumentParser();p.add_argument('model');p.add_argument('output');p=p.parse_args()
m=PosedGLB(p.model)
selected={f'{kind} {side}/0' for kind in ('coat sleeve','turned sleeve cuff') for side in ('R','L')}
def group(a,b):
 if b in selected or b.startswith('off-shoulder turned collar'):
  a_side=a.split(' ')[-1][0]; b_side=b.split(' ')[-1][0]
  return 'same sleeve attachment' if a_side==b_side else 'opposite sleeve'
 if b.startswith('Willow hair'):return 'hair'
 if 'hand' in b or b in ('head/0','visible upper torso and neck seat/0','eye.R/0','eye.L/0','mouth/0','leg R/0','leg L/0'):return 'body/hand'
 if b.startswith(('hilt','waist brass buckle','sheath','wearer-left sword','buckle')):return 'accessories'
 return 'other prior garments'
rows={}
for clip,t in [(None,0),('Willow_idle_turn_demo',1),('Willow_idle_turn_demo',3),('Shared hand flex diagnostic',.6)]:
 parts=list(m.parts(clip=clip,time=t)); st=time.monotonic();b={v.name:(v.points[v.triangles].min(1),v.points[v.triangles].max(1))for v in parts}
 key=f'{clip or "rest"}@{t}'
 sel=[v for v in parts if v.name in selected];selfs={a.name:len(exact(a.points,a.triangles,np.ones(len(a.triangles),bool)))for a in sel};pairs=[]
 for a,bp in itertools.combinations(parts,2):
  if a.name not in selected and bp.name not in selected:continue
  if a.name not in selected:a,bp=bp,a
  lo,hi=b[a.name];lb,hb=b[bp.name]
  ma=((hi>=lb.min(0))&(lo<=hb.max(0))).all(1);mb=((hb>=lo.min(0))&(lb<=hi.max(0))).all(1)
  if not ma.any()or not mb.any():continue
  x=cross_exact(a.points,a.triangles,bp.points,bp.triangles,selected_a=ma,selected_b=mb)
  if len(x):pairs.append({'a':a.name,'b':bp.name,'group':group(a.name,bp.name),'count':len(x),'firstPairs':x[:12].tolist()})
 counts=Counter()
 for q in pairs:counts[q['group']]+=q['count']
 rows[key]={'self':selfs,'counts':dict(counts),'pairs':pairs,'seconds':time.monotonic()-st}
 print(key,selfs,dict(counts),round(rows[key]['seconds'],3),[(q['a'],q['b'],q['count'])for q in pairs if q['group'] in ['body/hand','hair','same sleeve attachment']])
out={'model_sha256':hashlib.sha256(Path(p.model).read_bytes()).hexdigest(),'pose_results':rows}
Path(p.output).write_text(json.dumps(out,indent=2))
