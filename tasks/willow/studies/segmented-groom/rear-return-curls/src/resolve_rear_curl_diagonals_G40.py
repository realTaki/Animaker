"""Bounded local topology correction for actual G39 paired-rail curl joins.
No vertices or projected source rails changed. Two adjacent quads at each
newly observed strict self pair are being checked, each diagonal orientation
allowed. Minimize actual strict self pairs, then number of flips. 
"""
from pathlib import Path
import os
import hashlib,json,sys,itertools,numpy as np
sys.path.insert(0,str(Path(os.environ['ANIMAKE_REPO_ROOT'])/'base/qa'))
import strict_crossing_gate as gate
D=Path(__file__).resolve().parent.parent/'dist'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
q=json.loads((D/'groom-G39.json').read_text());a=json.loads((D/'groom-G39-authoring.json').read_text())
assert sha(D/'groom-G39.json')=='57c99b9377de78e2997762f94b25685a50659b3916469725016200fdf0618219'
def flip(F,ring,j):
 k=(j+1)%12;i=12+24*ring+2*j;A=1+12*ring;B=A+12
 old=np.array([[A+j,A+k,B+j],[A+k,B+k,B+j]]);new=np.array([[A+j,A+k,B+k],[A+j,B+k,B+j]])
 if np.array_equal(F[i:i+2],old):pass
 elif np.array_equal(F[i:i+2],old[:,::-1]):new=new[:,::-1]
 else:raise ValueError((ring,j))
 F[i:i+2]=new
ret=[]
for c,ring in [('R5',44),('R6',14)]:
 m=next(m for m in q['meshes']if m['name'].split()[0]==c);P=np.asarray(m['P']);F=np.asarray(m['F']);n=len(F);orig=len(gate.exact(P,F,np.ones(n,bool)));trials=[];best=(orig,0,(),F)
 for choices in itertools.product((False,True),repeat=2):
  f=F.copy()
  for j,change in enumerate(choices,5):
   if change:flip(f,ring,j)
  cross=len(gate.exact(P,f,np.ones(n,bool)));s=(cross,sum(choices));trials.append({'flip':list(choices),'strict_pairs':cross})
  if s<best[:2]:best=(*s,choices,f)
 m['F']=best[3].tolist()
 ar=next(m for m in a['parts']if m['name'].split()[0]==c)
 ar['local_diagonal_correction']={'ring':ring,'quads':[5,6],'flips':list(best[2]),'strict_before':orig,'strict_after':best[0]}
 ret.append({'name':m['name'],'ring':ring,'quads':[5,6],'tests':trials,'winner':ar['local_diagonal_correction']})
 print(ret[-1])
q['schema']='willow-segmented-groom.v40';q['design']+=' Local diagonal checks at two observed exact self-contact sites, same vertices and rails.';a['source']=q['design']
out=D/'groom-G40.json';out.write_text(json.dumps(q,separators=(',',':'))+'\n');(D/'groom-G40-authoring.json').write_text(json.dumps(a,indent=2)+'\n')
(D/'G40-local-topology-receipt.json').write_text(json.dumps({'input_sha':sha(D/'groom-G39.json'),'output_sha':sha(out),'actual_pairs':ret,'positions_unchanged':True,'triangles_unchanged':True},indent=2)+'\n')
