"""Actual part-name contact sets vs baseline, plus all 9 previously sampled native pose category contacts."""
import sys,json,time,hashlib
from pathlib import Path
import numpy as np
D,O,R=map(Path,sys.argv[1:4]);sys.path.insert(0,str(R/'base/qa'))
from posed_glb import PosedGLB,join
from strict_crossing_gate import cross_exact
def cat(n):
 n=n.split('/')[0]
 return 'head' if n in ('head','eye.R','eye.L','mouth') else 'hair' if n.startswith('hair.') else 'body'
def arrays(ps):
 p,i,_=join(ps);return p,i
def groups(parts):return {k:arrays([p for p in parts if cat(p.name)==k]) for k in ('head','hair','body')}
def pairs(parts,hist):
 # Join each semantic group exactly once. cross_exact returns original triangle
 # IDs, so the actual owner map recovers every named pair without thousands
 # of tiny repeated broad-phase invocations.
 group={}
 for k in ('head','hair','body'):
  members=[p for p in parts if cat(p.name)==k]
  P,I,owner=join(members)
  group[k]=(P,I,owner,[p.name for p in members])
 out={}
 for a,b in [('head','hair'),('body','hair'),('head','body')]:
  P,I,ma,na=group[a];Q,J,mb,nb=group[b]
  pp=cross_exact(P,I,Q,J)
  for i,j in pp:
   key='|'.join(sorted((na[ma[i]],nb[mb[j]])));out[key]=out.get(key,0)+1
  assert len(pp)==hist['crossCategoriesNeutral'][a+' x '+b]
 # Original and reduced QA already audited exact every hair leaf pair.
 for x,y,n in hist['hairInterpanelPairsNeutral']:
  out['|'.join(sorted((x,y)))]=n
 return out
orig=PosedGLB(D/'manju-rebuild.glb');cand=PosedGLB(O/'manju-semantic-reduced.glb')
begin=time.monotonic();a=pairs(orig.parts(),json.load(open(D/'qa-final.json')));b=pairs(cand.parts(),json.load(open(O/'qa-reduced.json')));new={k:b[k] for k in sorted(set(b)-set(a))};gone={k:a[k] for k in sorted(set(a)-set(b))}
print('neutral part sets',len(a),len(b),'new',new,'gone',gone,flush=True)
(O/'neutral-contact-identity.json').write_text(json.dumps({'original':a,'reduced':b,'new':new,'gone':gone},indent=2))
def count(parts):
 g=groups(parts);return {a+' x '+b:len(cross_exact(*g[a],*g[b])) for a,b in [('head','hair'),('body','hair'),('head','body')]}
poses=[];base=json.load(open(D/'pose-contact.json'))['rows']
for row in base:
 x=count(cand.parts(clip=row['clip'],time=row['time']))
 poses.append({'clip':row['clip'],'time':row['time'],'old':row['pairs'],'new':x})
 print(row['clip'],row['time'],x,flush=True)
data={'candidateSHA256':hashlib.sha256((O/'manju-semantic-reduced.glb').read_bytes()).hexdigest(),'neutralOriginalParts':a,'neutralReducedParts':b,'newPartContacts':new,'gonePartContacts':gone,'poseRows':poses,'seconds':time.monotonic()-begin,'scope':'actual strict noncoplanar triangle crossings; cross named head/hair/body groups and interhair part pairs. Does not count body×body garment overlap or continuous swept contacts. Counts depend on triangulation; part-name pair identity is stricter comparator.'}
(O/'contact-audit.json').write_text(json.dumps(data,indent=2))
