"""Final geometry-preserving local diagonal selection on G41 observed
two new physical pairs. Reuse exactly the prior local topology method.
"""
import os,sys,json,hashlib,itertools,numpy as np
from pathlib import Path
sys.path.insert(0,str(Path(os.environ['ANIMAKE_REPO_ROOT'])/'base/qa'))
import strict_crossing_gate as g
D=Path(__file__).resolve().parent.parent/'dist';sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
q=json.loads((D/'groom-G41.json').read_text());a=json.loads((D/'groom-G41-authoring.json').read_text());assert sha(D/'groom-G41.json')=='84cd6ef0a0a84016a31d53b1ff9eeb49465c25a718e9e3d7f5474018a5e0ff10'
m=next(x for x in q['meshes']if x['name'].startswith('R5 '));P=np.asarray(m['P']);F=np.asarray(m['F']);opts=[(41,5),(41,6),(42,5),(42,6)]
def flip(F,r,j):
 i=12+24*r+2*j;A=1+12*r;B=A+12;k=(j+1)%12;old=np.array([[A+j,A+k,B+j],[A+k,B+k,B+j]]);new=np.array([[A+j,A+k,B+k],[A+j,B+k,B+j]])
 if np.array_equal(F[i:i+2],old):pass
 elif np.array_equal(F[i:i+2],old[:,::-1]):new=new[:,::-1]
 else:raise ValueError((r,j))
 F[i:i+2]=new
tr=[];best=(len(g.exact(P,F,np.ones(len(F),bool))),0,[False]*4,F)
for z in itertools.product((False,True),repeat=4):
 f=F.copy()
 for key,do in zip(opts,z):
  if do:flip(f,*key)
 n=len(g.exact(P,f,np.ones(len(f),bool)));tr.append({'flip':list(z),'self':n})
 if (n,sum(z))<best[:2]:best=(n,sum(z),list(z),f)
m['F']=best[-1].tolist();rec={'local_quad_options':opts,'winner':best[2],'R5_strict_self':best[0],'before':tr[0]['self'],'tests':tr,'exact_positions':True}
next(x for x in a['parts']if x['name'].startswith('R5 '))['final_local_diagonal_correction']=rec
q['schema']='willow-segmented-groom.v42';q['design']+=' Final two local quad junction diagonals chosen by strict physical contact checks, no geometry changes.';a['source']=q['design']
out=D/'groom-G42.json';out.write_text(json.dumps(q,separators=(',',':'))+'\n');(D/'groom-G42-authoring.json').write_text(json.dumps(a,indent=2)+'\n')
(D/'G42-local-topology-receipt.json').write_text(json.dumps({'input':sha(D/'groom-G41.json'),'output':sha(out),'result':rec},indent=2)+'\n')
print(rec,'sha',sha(out))
